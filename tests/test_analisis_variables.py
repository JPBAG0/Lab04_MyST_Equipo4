"""Pruebas del objetivo del analisis de variables: sin fuga mas alla del fin del entrenamiento."""
import numpy as np
import pandas as pd
import pytest

from analisis_variables import objetivos, retorno_futuro


def test_retorno_futuro_a_mano():
    """Con cierres 100, 110, 121 el retorno a 1 hora es log(1.1) y a 2 horas log(1.21); el final queda en NaN."""
    precios = pd.DataFrame({"close": [100.0, 110.0, 121.0]}, index=pd.date_range("2020-01-01", periods=3, freq="h"))
    assert retorno_futuro(precios, 1).iloc[0] == pytest.approx(np.log(1.1))
    assert retorno_futuro(precios, 2).iloc[0] == pytest.approx(np.log(1.21))
    assert retorno_futuro(precios, 1).iloc[-1:].isna().all()


def test_objetivo_no_usa_precios_posteriores_al_train(precios_sinteticos):
    """Recortar los precios al fin del train deja en NaN las ultimas 24 filas y no cambia las demas."""
    fin_train = 1_000
    completo = objetivos(precios_sinteticos)
    recortado = objetivos(precios_sinteticos.iloc[:fin_train])
    assert recortado["ret_fut_24"].iloc[-24:].isna().all()
    assert recortado["ret_fut_1"].iloc[-1:].isna().all()
    pd.testing.assert_frame_equal(recortado.iloc[: fin_train - 24], completo.iloc[: fin_train - 24])


def test_retorno_futuro_exige_la_barra_exacta():
    """Si falta la barra t + h el objetivo es NaN, no el cierre de otra hora."""
    indice = pd.DatetimeIndex(["2020-01-01 00:00", "2020-01-01 02:00"])
    precios = pd.DataFrame({"close": [100.0, 120.0]}, index=indice)
    assert np.isnan(retorno_futuro(precios, 1).iloc[0])
