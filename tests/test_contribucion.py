"""Pruebas de la contribucion con drawdown, del horizonte en horas y de la creencia."""
import numpy as np
import pandas as pd
import pytest

from creencia import calcular_creencia, filtrar
from env import LARGO, ParametrosEnv, TradingEnv
from reward import Transicion, crecimiento_log, crecimiento_log_con_drawdown, drawdown_agregado

SEED = 42


def _precios(apertura, maximo, minimo, cierre, fechas=None) -> pd.DataFrame:
    fechas = fechas if fechas is not None else pd.date_range("2020-01-01", periods=len(apertura), freq="h")
    return pd.DataFrame({"open": apertura, "high": maximo, "low": minimo, "close": cierre}, index=fechas)


def test_drawdown_de_la_operacion_de_referencia():
    """Operacion de referencia: el peor precio es el minimo de 99.5 en la barra de entrada.

    Peor capital = 10,000 - 12.50 de costo de entrada + 100 * (99.5 - 100) = 9,937.50, un drawdown
    de 0.625%. Con peso 1 la contribucion es log(1.03745) - 0.00625.
    """
    precios = _precios([100.0, 100.0, 100.5, 104.0, 104.0], [100.5, 101.0, 104.5, 104.5, 104.5],
                       [99.5, 99.5, 100.0, 103.5, 103.5], [100.0, 100.5, 104.0, 104.0, 104.0])
    parametros = ParametrosEnv(horizonte=3, stop=0.02, take=0.04, contribucion="crecimiento_log_drawdown",
                               peso_drawdown=1.0)
    env = TradingEnv(precios, np.zeros((5, 2)), parametros)
    env.reset(seed=SEED)
    _, recompensa, _, _, info = env.step(LARGO)
    assert info["operacion"]["peor_capital"] == pytest.approx(9_937.5)
    assert recompensa == pytest.approx(np.log(1.03745) - 0.00625)


def test_drawdown_solo_cuenta_lo_que_profundiza():
    """Dentro de un drawdown previo de 10%, una perdida que no baja del valle previo no se penaliza."""
    t = Transicion(capital_antes=9_000.0, capital_despues=9_100.0, peor_capital=9_000.0, pico_antes=10_000.0)
    assert drawdown_agregado(t) == 0.0
    assert crecimiento_log_con_drawdown(t) == pytest.approx(crecimiento_log(t))
    t = Transicion(capital_antes=9_000.0, capital_despues=8_800.0, peor_capital=8_500.0, pico_antes=10_000.0)
    assert drawdown_agregado(t) == pytest.approx(0.05)


def test_horizonte_en_horas_con_hueco():
    """Con un hueco de 2 horas, un horizonte de 4 horas cierra en la barra de las 04:00, no en la cuarta fila."""
    fechas = pd.DatetimeIndex(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 04:00",
                               "2020-01-01 05:00", "2020-01-01 06:00"])
    plano = [100.0] * 5
    env = TradingEnv(_precios(plano, plano, plano, plano, fechas), np.zeros((5, 1)), ParametrosEnv(horizonte=4))
    env.reset(seed=SEED)
    _, _, _, _, info = env.step(LARGO)
    assert info["operacion"]["razon_salida"] == "horizonte"
    assert info["operacion"]["fecha_salida"] == pd.Timestamp("2020-01-01 04:00")


def test_creencia_causal_y_sensible_a_huecos(precios_sinteticos):
    """La creencia en i con datos hasta i es igual a la de la serie completa, y un hueco sube la incertidumbre."""
    completa = calcular_creencia(precios_sinteticos)
    for i in (50, 777, 1_499):
        truncada = calcular_creencia(precios_sinteticos.iloc[: i + 1])
        np.testing.assert_allclose(truncada.iloc[-1].to_numpy(), completa.iloc[i].to_numpy(), rtol=1e-12)
    con_hueco = precios_sinteticos.drop(precios_sinteticos.index[1_000:1_048])
    alfa = filtrar(con_hueco)["alfa"]
    despues = con_hueco.index[1_000]
    assert alfa.loc[despues] < alfa.iloc[999]
