"""Pruebas de causalidad y de ventanas por calendario de las variables de mercado (data.py)."""
import numpy as np
import pandas as pd
import pytest

from data import calcular_features, calcular_variables

SEED = 42


@pytest.fixture
def precios_con_huecos(precios_sinteticos: pd.DataFrame) -> pd.DataFrame:
    """Serie sintetica con el patron del archivo real: sin la barra de las 00:00 y un hueco de 50 horas."""
    sin_medianoche = precios_sinteticos[precios_sinteticos.index.hour != 0]
    hueco = (sin_medianoche.index >= "2020-02-01 05:00") & (sin_medianoche.index < "2020-02-03 07:00")
    return sin_medianoche[~hueco]


def test_variables_causales_con_huecos(precios_con_huecos):
    """Todas las candidatas en la fila i con datos hasta i coinciden con las calculadas sobre la serie completa."""
    completas = calcular_variables(precios_con_huecos)
    for i in (300, 744, 745, 1_000, len(precios_con_huecos) - 1):
        truncadas = calcular_variables(precios_con_huecos.iloc[: i + 1])
        pd.testing.assert_series_equal(truncadas.iloc[-1], completas.iloc[i], check_names=False, rtol=1e-12)


def test_ret_24_usa_horas_de_calendario(precios_con_huecos):
    """ret_24 compara contra el ultimo cierre conocido 24 horas antes, no contra 24 filas antes."""
    features = calcular_features(precios_con_huecos)
    cierre = precios_con_huecos["close"]
    fecha = pd.Timestamp("2020-01-10 05:00")
    esperado = np.log(cierre[fecha] / cierre[pd.Timestamp("2020-01-09 05:00")])
    assert features.loc[fecha, "ret_24"] == pytest.approx(esperado, rel=1e-12)
    # A las 01:00 falta la barra de las 00:00: 24 horas antes es la barra de las 01:00 del dia anterior.
    fecha = pd.Timestamp("2020-01-10 01:00")
    esperado = np.log(cierre[fecha] / cierre[pd.Timestamp("2020-01-09 01:00")])
    assert features.loc[fecha, "ret_24"] == pytest.approx(esperado, rel=1e-12)


def test_volatilidad_ignora_el_salto_sobre_un_hueco(precios_con_huecos):
    """vol_24 tras el hueco usa solo retornos entre barras consecutivas y exige 12 de ellos.

    El hueco termina con la barra de 2020-02-03 07:00, cuyo retorno salta 50 horas y se excluye.
    A las 18:00 hay 11 retornos validos (08:00 a 18:00): no alcanza el minimo y la variable es NaN.
    A las 20:00 hay 13 (08:00 a 20:00): la variable es su desviacion estandar.
    """
    features = calcular_features(precios_con_huecos)
    cierre = precios_con_huecos["close"]
    assert np.isnan(features.loc[pd.Timestamp("2020-02-03 18:00"), "vol_24"])
    tramo = cierre.loc["2020-02-03 07:00":"2020-02-03 20:00"]
    esperado = np.log(tramo / tramo.shift(1)).iloc[1:].std()
    assert features.loc[pd.Timestamp("2020-02-03 20:00"), "vol_24"] == pytest.approx(esperado, rel=1e-12)
