"""Entorno Gymnasium de BTCUSDT horario con formulacion semi-Markov (3.3).

El agente decide solo cuando esta plano. Si abre una posicion, el entorno la lleva hasta su
cierre (horizonte, stop-loss o take-profit) y regresa una sola transicion: estado en la
apertura, accion, contribucion en el cierre, estado en el cierre y duracion real en `info`.

Convenciones:
- La decision en t usa barras hasta t y se ejecuta en la apertura de t+1.
- Si el stop y el take-profit caen en la misma barra, por defecto se ejecuta primero el stop.
- Si una barra abre mas alla del stop o del take-profit, se llena en esa apertura.
- El horizonte se mide en horas de calendario desde la apertura, no en filas: desde 2025 el
  archivo omite barras y 24 filas pueden abarcar mas de 24 horas.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from reward import COSTO_POR_LADO, LAMBDA_DRAWDOWN, Transicion, contribucion, pnl_operacion

PLANO, LARGO, CORTO = 0, 1, 2
N_FISICAS = 3  # capital relativo, drawdown actual y barras desde el ultimo cierre


@dataclass(frozen=True)
class ParametrosEnv:
    """Parametros de diseno del entorno; los valores por defecto son los congelados para la corrida final.

    Se eligieron en validacion: docs/secciones/parametros.md (horizonte, stop, take-profit y cortos) y
    docs/secciones/contribucion.md (contribucion y peso del drawdown).
    """

    horizonte: int = 24  # horas maximas en posicion, contando la barra de entrada
    stop: float = 0.02  # distancia del stop-loss como fraccion del precio de entrada
    take: float = 0.04  # distancia del take-profit
    costo: float = COSTO_POR_LADO
    capital_inicial: float = 10_000.0
    largo_episodio: int | None = None  # None recorre todo el tramo (validacion y prueba)
    stop_primero: bool = True  # resolucion de la ambiguedad intrabarra
    permite_cortos: bool = True
    fraccion_ruina: float = 0.5  # el episodio termina si el capital cae a esta fraccion
    contribucion: str = "crecimiento_log_drawdown"  # elegida en validacion frente a "crecimiento_log"
    peso_drawdown: float = LAMBDA_DRAWDOWN  # solo lo usa la contribucion crecimiento_log_drawdown


class TradingEnv(gym.Env):
    """Entorno de una sola posicion a la vez sobre un tramo de precios y sus observaciones."""

    metadata = {"render_modes": []}

    def __init__(self, precios: pd.DataFrame, observaciones: np.ndarray, parametros: ParametrosEnv = ParametrosEnv()):
        super().__init__()
        if len(precios) != len(observaciones):
            raise ValueError("precios y observaciones deben tener el mismo numero de filas")
        self.p = parametros
        self.fechas = precios.index
        self.apertura = precios["open"].to_numpy(float)
        self.maximo = precios["high"].to_numpy(float)
        self.minimo = precios["low"].to_numpy(float)
        self.cierre = precios["close"].to_numpy(float)
        self._horas = ((self.fechas - self.fechas[0]) / pd.Timedelta(hours=1)).to_numpy(float)
        self.x = np.asarray(observaciones, dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.x.shape[1] + N_FISICAS,), dtype=np.float32)
        self.bitacora: list[dict] = []
        self._reiniciar_estado(0, len(self.x) - 1)

    def _reiniciar_estado(self, inicio: int, fin: int) -> None:
        """Coloca el estado fisico en su valor inicial para la ventana [inicio, fin]."""
        self.t, self.fin = inicio, fin
        self.capital = self.pico = self.p.capital_inicial
        self.barras_plano = 0
        self.bitacora = []

    def _obs(self) -> np.ndarray:
        """Vector de estado: variables de mercado hasta t mas el estado fisico."""
        fisicas = [
            np.log(self.capital / self.p.capital_inicial),
            self.capital / self.pico - 1.0,
            min(self.barras_plano, self.p.horizonte) / self.p.horizonte,
        ]
        return np.concatenate([self.x[self.t], np.asarray(fisicas, dtype=np.float32)]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Inicia un episodio: al azar dentro del tramo si hay `largo_episodio`, si no desde el inicio."""
        super().reset(seed=seed)
        ultimo = len(self.x) - 1
        if self.p.largo_episodio is None:
            inicio, fin = 0, ultimo
        else:
            inicio = int(self.np_random.integers(0, ultimo - self.p.largo_episodio))
            fin = inicio + self.p.largo_episodio
        self._reiniciar_estado(inicio, fin)
        return self._obs(), {}

    def _simular_operacion(self, lado: int) -> dict:
        """Abre en la apertura de t+1 y recorre las barras hasta el primer evento de cierre."""
        i_entrada = self.t + 1
        entrada = self.apertura[i_entrada]
        precio_stop = entrada * (1.0 - lado * self.p.stop)
        precio_take = entrada * (1.0 + lado * self.p.take)
        # Ultima barra cuya apertura cae dentro de las `horizonte` horas que empiezan en la entrada.
        limite = self._horas[i_entrada] + self.p.horizonte - 1
        ultima = min(int(np.searchsorted(self._horas, limite, side="right")) - 1, self.fin)
        ambigua = False
        completo = ultima < self.fin or self._horas[self.fin] >= limite
        k, salida, razon = ultima, self.cierre[ultima], "horizonte" if completo else "fin_datos"
        for i in range(i_entrada, ultima + 1):
            abre = self.apertura[i]
            if i > i_entrada and lado * (abre - precio_stop) <= 0:
                k, salida, razon = i, abre, "stop"
                break
            if i > i_entrada and lado * (abre - precio_take) >= 0:
                k, salida, razon = i, abre, "take_profit"
                break
            adverso = self.minimo[i] if lado == 1 else self.maximo[i]
            favorable = self.maximo[i] if lado == 1 else self.minimo[i]
            toca_stop = lado * (adverso - precio_stop) <= 0
            toca_take = lado * (favorable - precio_take) >= 0
            if toca_stop and toca_take:
                ambigua = True
                toca_take = not self.p.stop_primero
                toca_stop = self.p.stop_primero
            if toca_stop:
                k, salida, razon = i, precio_stop, "stop"
                break
            if toca_take:
                k, salida, razon = i, precio_take, "take_profit"
                break
        nocional = self.capital
        bruto, costos, neto = pnl_operacion(lado, entrada, salida, nocional, self.p.costo)
        peor = self._peor_capital(lado, entrada, nocional, i_entrada, k, razon, salida)
        return {
            "fecha_entrada": self.fechas[i_entrada],
            "fecha_salida": self.fechas[k],
            "razon_salida": razon,
            "lado": lado,
            "precio_entrada": entrada,
            "precio_salida": salida,
            "tamano": nocional / entrada,
            "nocional": nocional,
            "pnl_bruto": bruto,
            "costos": costos,
            "pnl_neto": neto,
            "duracion_barras": k - i_entrada + 1,
            "ambigua": ambigua,
            "indice_entrada": i_entrada,
            "indice_salida": k,
            "peor_capital": min(peor, nocional + neto),
        }

    def _peor_capital(self, lado: int, entrada: float, nocional: float, i_entrada: int, k: int,
                      razon: str, salida: float) -> float:
        """Minimo del capital valuado a mercado en la posicion, con el extremo adverso de cada barra.

        En la barra de salida por stop el extremo adverso es el precio de llenado; en las demas es el
        minimo (largo) o el maximo (corto) de la barra. Incluye el costo de entrada ya pagado.
        """
        extremos = (self.minimo if lado == 1 else self.maximo)[i_entrada : k + 1].copy()
        if razon == "stop":
            extremos[-1] = salida
        peor_precio = extremos.min() if lado == 1 else extremos.max()
        unidades = nocional / entrada
        return nocional - self.p.costo * nocional + lado * unidades * (peor_precio - entrada)

    def step(self, action: int):
        """Aplica la decision: esperar una barra o abrir una posicion y llevarla hasta su cierre."""
        accion = int(action)
        invalida = accion == CORTO and not self.p.permite_cortos
        capital_antes, pico_antes, t_antes = self.capital, self.pico, self.t
        operacion = None
        if accion == PLANO or invalida:
            self.t += 1
            self.barras_plano += 1
        else:
            operacion = self._simular_operacion(1 if accion == LARGO else -1)
            self.capital += operacion["pnl_neto"]
            self.pico = max(self.pico, self.capital)
            self.t = operacion["indice_salida"]
            self.barras_plano = 0
            self.bitacora.append(operacion)
        peor = operacion["peor_capital"] if operacion else self.capital
        transicion = Transicion(capital_antes, self.capital, peor, pico_antes)
        recompensa = float(contribucion(self.p.contribucion, transicion, self.p.peso_drawdown))
        terminated = bool(self.capital <= self.p.fraccion_ruina * self.p.capital_inicial)
        truncated = bool(self.t >= self.fin)
        info = {
            "capital": self.capital,
            "duracion": self.t - t_antes,
            "accion_invalida": invalida,
            "operacion": operacion,
        }
        return self._obs(), recompensa, terminated, truncated, info

    def bitacora_df(self) -> pd.DataFrame:
        """Regresa las operaciones del episodio en curso como tabla."""
        return pd.DataFrame(self.bitacora)
