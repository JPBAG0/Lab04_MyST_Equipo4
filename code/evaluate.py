"""Recorrido de politicas, lineas base, curva de capital, metricas y benchmarks (3.5 y 3.7)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from env import LARGO, PLANO, TradingEnv
from reward import COSTO_POR_LADO

BARRAS_POR_ANO = 24 * 365  # el mercado opera de forma continua
Politica = Callable[[np.ndarray], int]


def siempre_plano(_: np.ndarray) -> int:
    """Linea base: nunca opera."""
    return PLANO


def siempre_largo(_: np.ndarray) -> int:
    """Linea base: abre largo cada vez que esta plano."""
    return LARGO


def politica_aleatoria(semilla: int) -> Politica:
    """Linea base: elige plano, largo o corto con la misma probabilidad."""
    rng = np.random.default_rng(semilla)
    return lambda _: int(rng.integers(0, 3))


def recorrer(env: TradingEnv, politica: Politica, semilla: int) -> pd.DataFrame:
    """Corre un episodio completo con la politica y regresa la bitacora de operaciones."""
    obs, _ = env.reset(seed=semilla)
    fin = False
    while not fin:
        obs, _, terminated, truncated, _ = env.step(politica(obs))
        fin = terminated or truncated
    return env.bitacora_df()


def curva_horaria(bitacora: pd.DataFrame, precios: pd.DataFrame, capital_inicial: float) -> pd.Series:
    """Reconstruye el capital barra por barra, valuando a mercado las posiciones abiertas."""
    cierre = precios["close"].to_numpy(float)
    capital = np.full(len(cierre), np.nan)
    capital[0] = capital_inicial
    actual = capital_inicial
    for op in bitacora.itertuples():
        costo_entrada = op.costos * op.precio_entrada / (op.precio_entrada + op.precio_salida)
        tramo = slice(op.indice_entrada, op.indice_salida)
        capital[tramo] = actual - costo_entrada + op.lado * op.tamano * (cierre[tramo] - op.precio_entrada)
        actual += op.pnl_neto
        capital[op.indice_salida] = actual
    return pd.Series(capital, index=precios.index, name="capital").ffill()


def comprar_y_mantener(precios: pd.DataFrame, capital_inicial: float, costo: float = COSTO_POR_LADO) -> pd.Series:
    """Benchmark: compra en la primera apertura y vende en el ultimo cierre, con costo por lado."""
    unidades = capital_inicial * (1.0 - costo) / precios["open"].iloc[0]
    curva = unidades * precios["close"]
    curva.iloc[-1] *= 1.0 - costo
    return curva.rename("comprar_y_mantener")


def metricas(curva: pd.Series, bitacora: pd.DataFrame) -> dict[str, float]:
    """Calcula las metricas del enunciado (3.7) con tasa libre de riesgo cero."""
    retornos = curva.pct_change().dropna()
    anos = len(retornos) / BARRAS_POR_ANO
    total = curva.iloc[-1] / curva.iloc[0] - 1.0
    anualizado = (1.0 + total) ** (1.0 / anos) - 1.0
    volatilidad = retornos.std() * np.sqrt(BARRAS_POR_ANO)
    bajada = np.sqrt((retornos.clip(upper=0.0) ** 2).mean()) * np.sqrt(BARRAS_POR_ANO)
    media_anual = retornos.mean() * BARRAS_POR_ANO
    drawdown = (curva / curva.cummax() - 1.0).min()
    hay = len(bitacora) > 0
    return {
        "retorno_total": total,
        "retorno_anualizado": anualizado,
        "volatilidad_anualizada": volatilidad,
        "sharpe": media_anual / volatilidad if volatilidad > 0 else np.nan,
        "sortino": media_anual / bajada if bajada > 0 else np.nan,
        "max_drawdown": drawdown,
        "calmar": anualizado / abs(drawdown) if drawdown < 0 else np.nan,
        "hit_rate": (bitacora["pnl_neto"] > 0).mean() if hay else np.nan,
        "duracion_media_barras": bitacora["duracion_barras"].mean() if hay else np.nan,
        "rotacion_anual": 2.0 * bitacora["nocional"].sum() / curva.mean() / anos if hay else 0.0,
        "operaciones": float(len(bitacora)),
    }


def evaluar(env: TradingEnv, politica: Politica, precios: pd.DataFrame, semilla: int) -> tuple[dict, pd.DataFrame, pd.Series]:
    """Recorre el tramo y regresa (metricas, bitacora, curva de capital horaria)."""
    bitacora = recorrer(env, politica, semilla)
    curva = curva_horaria(bitacora, precios, env.p.capital_inicial)
    return metricas(curva, bitacora), bitacora, curva
