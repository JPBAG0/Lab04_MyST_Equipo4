"""Componente de creencia del estado (3.2): volatilidad estimada con su incertidumbre.

Modelo: el retorno horario es r_t ~ N(0, 1/tau_t) y la precision tau_t tiene una creencia
Gamma(alfa_t, beta_t). Cada hora de calendario la creencia "olvida" con un factor delta
(alfa y beta se multiplican por delta), y cada retorno observado la actualiza de forma conjugada:

    alfa_t = delta**h * alfa_{t-1} + 1/2
    beta_t = delta**h * beta_{t-1} + r_t**2 / 2

donde h son las horas transcurridas desde la ultima barra. Con datos completos alfa converge a
1 / (2 (1 - delta)); despues de un hueco del archivo alfa cae y la incertidumbre sube, que es
justo lo que debe saber el agente en 2025 y 2026. Es causal: el valor en t solo usa barras hasta t.

La predictiva de r_{t+1} es t de Student con 2 alfa grados de libertad y escala sqrt(beta/alfa);
delta se elige maximizando su log-verosimilitud en el entrenamiento (`elegir_delta`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from data import UNA_HORA, retornos_horarios

DELTA = 0.90  # vida media de 6.6 h; criterio en elegir_delta y en docs/secciones/formulacion.md
DELTAS_CANDIDATOS = (0.85, 0.88, 0.90, 0.92, 0.94, 0.97, 0.99)
ALFA_0, BETA_0 = 2.5, 2.5 * 1e-4  # creencia inicial difusa: volatilidad horaria de ~1%
COLUMNAS = ["creencia_vol", "creencia_incertidumbre"]


def filtrar(precios: pd.DataFrame, delta: float = DELTA) -> pd.DataFrame:
    """Regresa alfa y beta de la creencia sobre la precision en cada barra (despues de ver su retorno)."""
    retorno = retornos_horarios(precios).to_numpy(float)
    horas = (precios.index.to_series().diff() / UNA_HORA).fillna(1.0).to_numpy(float)
    alfa, beta = np.empty(len(retorno)), np.empty(len(retorno))
    a, b = ALFA_0, BETA_0
    for t, (r, h) in enumerate(zip(retorno, horas)):
        olvido = delta**h
        a, b = olvido * a, olvido * b
        if not np.isnan(r):
            a, b = a + 0.5, b + 0.5 * r * r
        # Piso para que la media y la varianza de 1/tau existan aun despues de un hueco muy largo.
        a = max(a, 2.0 + 1e-6)
        alfa[t], beta[t] = a, b
    return pd.DataFrame({"alfa": alfa, "beta": beta}, index=precios.index)


def resumir(parametros: pd.DataFrame) -> pd.DataFrame:
    """Lleva (alfa, beta) a las dos variables de creencia del estado.

    - creencia_vol: log de la volatilidad horaria esperada, sqrt(E[sigma^2]) = sqrt(beta / (alfa - 1)).
    - creencia_incertidumbre: log del coeficiente de variacion de sigma^2, 1 / sqrt(alfa - 2).
    """
    alfa, beta = parametros["alfa"], parametros["beta"]
    return pd.DataFrame(
        {
            "creencia_vol": 0.5 * np.log(beta / (alfa - 1.0)),
            "creencia_incertidumbre": -0.5 * np.log(alfa - 2.0),
        },
        index=parametros.index,
    )


def calcular_creencia(precios: pd.DataFrame, delta: float = DELTA) -> pd.DataFrame:
    """Variables de creencia del estado, causales."""
    return resumir(filtrar(precios, delta))


def log_verosimilitud_predictiva(precios: pd.DataFrame, delta: float) -> float:
    """Log-verosimilitud media del siguiente retorno horario bajo la predictiva t de Student."""
    parametros = filtrar(precios, delta)
    siguiente = retornos_horarios(precios).shift(-1)
    validos = siguiente.notna()
    alfa, beta = parametros["alfa"][validos], parametros["beta"][validos]
    escala = np.sqrt(beta / alfa)
    return float(stats.t.logpdf(siguiente[validos], df=2.0 * alfa, scale=escala).mean())


def elegir_delta(precios_train: pd.DataFrame, candidatos: tuple[float, ...] = DELTAS_CANDIDATOS) -> pd.DataFrame:
    """Tabla de log-verosimilitud predictiva por delta, calculada solo con el entrenamiento."""
    filas = [{"delta": d, "vida_media_horas": np.log(0.5) / np.log(d),
              "log_verosimilitud": log_verosimilitud_predictiva(precios_train, d)} for d in candidatos]
    return pd.DataFrame(filas)
