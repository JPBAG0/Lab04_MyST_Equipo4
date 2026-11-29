"""Las cuatro pruebas obligatorias del enunciado (3.11)."""
import warnings

import numpy as np
import pandas as pd
import pytest
from stable_baselines3.common.env_checker import check_env

from data import Normalizador, calcular_features
from env import LARGO, ParametrosEnv, TradingEnv
from evaluate import politica_aleatoria, recorrer

SEED = 42


def _env(precios: pd.DataFrame, parametros: ParametrosEnv = ParametrosEnv()) -> TradingEnv:
    """Entorno sobre precios sinteticos con sus variables normalizadas."""
    features = calcular_features(precios).dropna()
    observaciones = Normalizador.ajustar(features).transformar(features)
    return TradingEnv(precios.loc[observaciones.index], observaciones.to_numpy(), parametros)


def test_check_env_sin_advertencias(precios_sinteticos):
    """1. El entorno cumple el contrato de Gymnasium sin emitir advertencias."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(_env(precios_sinteticos), warn=True)


def test_causalidad_de_la_observacion(precios_sinteticos):
    """2. La observacion en i calculada con datos hasta i es igual a la de la serie completa."""
    completas = calcular_features(precios_sinteticos)
    normalizador = Normalizador.ajustar(completas.dropna().iloc[:800])
    for i in (200, 777, 1_234, 1_499):
        truncadas = calcular_features(precios_sinteticos.iloc[: i + 1])
        esperado = normalizador.transformar(completas.iloc[[i]]).to_numpy()
        obtenido = normalizador.transformar(truncadas.iloc[[-1]]).to_numpy()
        np.testing.assert_allclose(obtenido, esperado, rtol=1e-9, atol=1e-12)


def test_operacion_de_referencia():
    """3. Operacion calculada a mano: largo en 100, take-profit de 4% en la segunda barra.

    Capital 10,000 -> 100 unidades. Bruto = 100 * (104 - 100) = 400.
    Costos = 0.00125 * (10,000 + 10,400) = 25.50. Neto = 374.50. Duracion = 2 barras.
    """
    precios = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.5, 104.0, 104.0],
            "high": [100.5, 101.0, 104.5, 104.5, 104.5],
            "low": [99.5, 99.5, 100.0, 103.5, 103.5],
            "close": [100.0, 100.5, 104.0, 104.0, 104.0],
        },
        index=pd.date_range("2020-01-01", periods=5, freq="h"),
    )
    parametros = ParametrosEnv(horizonte=3, stop=0.02, take=0.04, contribucion="crecimiento_log")
    env = TradingEnv(precios, np.zeros((5, 2)), parametros)
    env.reset(seed=SEED)
    _, recompensa, _, _, info = env.step(LARGO)
    operacion = info["operacion"]
    assert operacion["razon_salida"] == "take_profit"
    assert operacion["duracion_barras"] == 2
    assert operacion["precio_entrada"] == 100.0 and operacion["precio_salida"] == 104.0
    assert operacion["pnl_bruto"] == pytest.approx(400.0)
    assert operacion["costos"] == pytest.approx(25.5)
    assert operacion["pnl_neto"] == pytest.approx(374.5)
    assert info["capital"] == pytest.approx(10_374.5)
    assert recompensa == pytest.approx(np.log(1.03745))


def test_identidad_contable(precios_sinteticos):
    """4. Capital final = capital inicial + suma del P&L neto de la bitacora."""
    env = _env(precios_sinteticos)
    bitacora = recorrer(env, politica_aleatoria(SEED), SEED)
    assert len(bitacora) > 10
    assert env.capital == pytest.approx(env.p.capital_inicial + bitacora["pnl_neto"].sum(), rel=1e-12)
