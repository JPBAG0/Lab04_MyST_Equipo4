"""Pruebas obligatorias (3.11) repetidas sobre el BTCUSDT real y sobre los artefactos entregados.

Las de test_env.py usan una caminata aleatoria. Estas comprueban lo mismo con el archivo de Canvas,
incluidos los huecos de 2025 y 2026, y la identidad contable con las bitacoras de la corrida final.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from stable_baselines3.common.env_checker import check_env

from data import calcular_features, cargar_precios, preparar_fold
from env import ParametrosEnv, TradingEnv
from evaluate import curva_horaria, politica_aleatoria, recorrer

ARTEFACTOS = Path(__file__).resolve().parents[1] / "artifacts"
SEED = 42
CAPITAL = 10_000.0


@pytest.fixture(scope="module")
def precios() -> pd.DataFrame:
    """BTCUSDT horario del archivo de Canvas, limpio."""
    return cargar_precios()


def test_causalidad_con_datos_reales(precios):
    """Las variables en i calculadas con datos hasta i son iguales a las de la serie completa.

    Se revisan el fin del train del fold 1, la primera barra despues del hueco mas largo
    (145 horas desde 2025-07-16, con la mitad de las variables aun sin datos suficientes), la
    primera barra con las 12 variables definidas cuya ventana de 168 horas todavia incluye horas del hueco,
    y la ultima barra del archivo.
    """
    completas = calcular_features(precios)
    fin_train = precios.index.get_indexer([pd.Timestamp("2021-12-31 23:00")])[0]
    tras_hueco = int(np.argmax(precios.index.to_series().diff().to_numpy()[1:])) + 1
    assert (precios.index[tras_hueco] - precios.index[tras_hueco - 1]) == pd.Timedelta(hours=146)
    completa = tras_hueco + int(np.argmax(completas.iloc[tras_hueco:].notna().all(axis=1).to_numpy()))
    assert precios.index[completa] - pd.Timedelta(hours=168) < precios.index[tras_hueco]
    for i in (fin_train, tras_hueco, completa, len(precios) - 1):
        truncadas = calcular_features(precios.iloc[: i + 1])
        np.testing.assert_allclose(truncadas.iloc[-1].to_numpy(float), completas.iloc[i].to_numpy(float),
                                   rtol=1e-9, atol=1e-12, equal_nan=True)


def test_check_env_con_datos_reales(precios):
    """El entorno sobre la validacion del fold 4 (2025, con huecos) pasa check_env sin advertencias."""
    val = preparar_fold(precios, 4).tramos["val"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(TradingEnv(val.precios, val.observaciones.to_numpy(), ParametrosEnv()), warn=True)


def test_identidad_contable_con_datos_reales(precios):
    """Con la politica aleatoria sobre la prueba del fold 4, capital final = inicial + suma del P&L neto."""
    prueba = preparar_fold(precios, 4).tramos["test"]
    env = TradingEnv(prueba.precios, prueba.observaciones.to_numpy(), ParametrosEnv(fraccion_ruina=0.0))
    bitacora = recorrer(env, politica_aleatoria(SEED), SEED)
    assert len(bitacora) > 10
    assert env.capital == pytest.approx(env.p.capital_inicial + bitacora["pnl_neto"].sum(), rel=1e-12)


@pytest.mark.parametrize("fold", [1, 2, 3, 4])
def test_identidad_contable_de_la_corrida_entregada(precios, fold):
    """En cada trade_log entregado, inicial + suma del P&L neto = capital final de la curva = retorno de metrics_summary."""
    bitacora = pd.read_csv(ARTEFACTOS / f"trade_log_fold_{fold}.csv")
    final = CAPITAL + bitacora["pnl_neto"].sum()
    curva = curva_horaria(bitacora, preparar_fold(precios, fold).tramos["test"].precios, CAPITAL)
    resumen = pd.read_csv(ARTEFACTOS / "metrics_summary.csv", dtype={"fold": str})
    agente = resumen[(resumen["fold"] == str(fold)) & (resumen["politica"] == "agente_elegido")].iloc[0]
    assert curva.iloc[-1] == pytest.approx(final, rel=1e-12)
    assert CAPITAL * (1.0 + agente["retorno_total"]) == pytest.approx(final, rel=1e-9)
