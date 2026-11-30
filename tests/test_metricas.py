"""Pruebas de metricas() y de los benchmarks de evaluate.py con casos calculados a mano."""
import numpy as np
import pandas as pd
import pytest

from data import FOLDS, cargar_sp500
from evaluate import comprar_y_mantener, exceso_sobre, indexar, metricas, relacion_con_btc

CAPITAL = 10_000.0


def _bitacora_vacia() -> pd.DataFrame:
    """Bitacora sin operaciones, como la que main.py pasa para un benchmark."""
    return pd.DataFrame()


def test_comprar_y_mantener_a_mano():
    """Compra en la apertura de la barra 1 (100) y vende en el cierre de la ultima (110).

    100 unidades. Bruto = 100 * (110 - 100) = 1,000. Costos = 0.00125 * 100 * (100 + 110) = 26.25.
    Costo de entrada = 0.00125 * 10,000 = 12.50.
    Curva: barra 0 = 10,000 (aun sin comprar); barra 1 = 10,000 - 12.50 + 100 * (110 - 100) = 10,987.50;
    barra 2 = 10,000 - 12.50 + 100 * (121 - 100) = 12,087.50; barra 3 = 10,000 + 1,000 - 26.25 = 10,973.75.
    """
    precios = pd.DataFrame(
        {"open": [100.0, 100.0, 110.0, 121.0], "close": [100.0, 110.0, 121.0, 110.0]},
        index=pd.date_range("2020-01-01", periods=4, freq="h"),
    )
    curva = comprar_y_mantener(precios, CAPITAL)
    np.testing.assert_allclose(curva.to_numpy(), [10_000.0, 10_987.5, 12_087.5, 10_973.75])
    assert metricas(curva, _bitacora_vacia())["retorno_total"] == pytest.approx(0.097375)


def test_metricas_a_mano():
    """Curva diaria 100, 101, 99.99, 100.9899: retornos +1%, -1%, +1% en 3 dias.

    Anos = 3/365 y barras por ano = 365.
    Total = 0.009899. Anualizado = 1.009899^(365/3) - 1 = e^(121.667 * 0.0098503) - 1 = 2.31495.
    Media = 0.003333; desviacion (n-1) = 0.011547; volatilidad = 0.011547 * raiz(365) = 0.220605.
    Sharpe = 0.003333 * 365 / 0.220605 = 5.5151.
    Semidesviacion = raiz(0.01^2 / 3) = 0.0057735; anualizada = 0.110302; Sortino = 1.216667 / 0.110302 = 11.030.
    Drawdown maximo = 99.99 / 101 - 1 = -1%. Calmar = 2.31495 / 0.01 = 231.50.
    """
    curva = pd.Series([100.0, 101.0, 99.99, 100.9899], index=pd.date_range("2021-01-01", periods=4, freq="D"))
    m = metricas(curva, _bitacora_vacia())
    assert m["retorno_total"] == pytest.approx(0.009899, rel=1e-6)
    assert m["retorno_anualizado"] == pytest.approx(2.31495, rel=1e-4)
    assert m["volatilidad_anualizada"] == pytest.approx(0.220605, rel=1e-4)
    assert m["sharpe"] == pytest.approx(5.5151, rel=1e-4)
    assert m["sortino"] == pytest.approx(11.030, rel=1e-4)
    assert m["max_drawdown"] == pytest.approx(-0.01, rel=1e-9)
    assert m["calmar"] == pytest.approx(231.50, rel=1e-4)
    assert np.isnan(m["hit_rate"]) and m["rotacion_anual"] == 0.0


def test_anualizacion_con_huecos_usa_tiempo_de_calendario():
    """3 retornos en 6 horas de calendario (falta de 02:00 a 04:00): 4,380 barras por ano, no 8,760.

    Volatilidad = 0.011547 * raiz(4,380) = 0.76420; contando filas como horas saldria 1.0807.
    """
    indice = pd.DatetimeIndex(["2021-01-01 00:00", "2021-01-01 01:00", "2021-01-01 05:00", "2021-01-01 06:00"])
    curva = pd.Series([100.0, 101.0, 99.99, 100.9899], index=indice)
    assert metricas(curva, _bitacora_vacia())["volatilidad_anualizada"] == pytest.approx(0.76420, rel=1e-4)


def test_metricas_de_operaciones_a_mano():
    """Dos operaciones en un ano con capital medio de 10,000.

    A: compra 10,000 (100 unidades) y vende a 110 = 11,000; P&L +973.75; de 01:00 a 03:00 = 3 horas, 3 barras.
    B: compra 5,000 (50 unidades) y vende a 90 = 4,500; P&L -510; de 00:00 a 09:00 = 10 horas, 8 barras (hueco).
    Hit rate = 1/2. Duracion media = 6.5 horas y 5.5 barras.
    Rotacion = (10,000 + 11,000 + 5,000 + 4,500) / 10,000 / 1 ano = 3.05.
    """
    bitacora = pd.DataFrame(
        {
            "fecha_entrada": pd.to_datetime(["2021-03-01 01:00", "2021-06-01 00:00"]),
            "fecha_salida": pd.to_datetime(["2021-03-01 03:00", "2021-06-01 09:00"]),
            "nocional": [10_000.0, 5_000.0],
            "tamano": [100.0, 50.0],
            "precio_salida": [110.0, 90.0],
            "pnl_neto": [973.75, -510.0],
            "duracion_barras": [3, 8],
        }
    )
    curva = pd.Series([CAPITAL, CAPITAL], index=pd.DatetimeIndex(["2021-01-01", "2022-01-01"]))
    m = metricas(curva, bitacora)
    assert m["hit_rate"] == pytest.approx(0.5)
    assert m["duracion_media_horas"] == pytest.approx(6.5)
    assert m["duracion_media_barras"] == pytest.approx(5.5)
    assert m["rotacion_anual"] == pytest.approx(3.05)
    assert m["operaciones"] == 2.0


def test_indexar_no_usa_cierres_futuros():
    """Cierres del indice publicados a las 21:00: 100 el dia 1 y 110 el dia 2.

    A las 20:00 del dia 2 el ultimo cierre publicado sigue siendo 100: curva = 10,000 - 12.50 = 9,987.50.
    A las 21:00 del dia 2 vale 10,000 - 12.50 + 100 * 10 = 10,987.50; al final (22:00) se vende: 10,973.75.
    La bitacora es una sola operacion de 100 a 110 con P&L neto de 973.75.
    """
    cierres = pd.Series([100.0, 110.0], index=pd.DatetimeIndex(["2020-01-01 21:00", "2020-01-02 21:00"]))
    fechas = pd.date_range("2020-01-01 20:00", "2020-01-02 22:00", freq="h")
    precios = pd.DataFrame(index=fechas)
    bitacora, curva = indexar(cierres, precios, CAPITAL)
    assert curva.iloc[0] == CAPITAL
    assert curva.loc["2020-01-02 20:00"] == pytest.approx(9_987.5)
    assert curva.loc["2020-01-02 21:00"] == pytest.approx(10_987.5)
    assert curva.iloc[-1] == pytest.approx(10_973.75)
    assert bitacora[["precio_entrada", "precio_salida"]].iloc[0].tolist() == [100.0, 110.0]
    assert bitacora["pnl_neto"].iloc[0] == pytest.approx(973.75)


def test_sp500_se_publica_al_cierre_de_nueva_york(tmp_path):
    """Las 16:00 de Nueva York son 21:00 UTC en invierno (4 de enero) y 20:00 UTC en verano (1 de julio).

    El 1 de enero es feriado: FRED lo trae vacio y se descarta.
    """
    ruta = tmp_path / "sp500.csv"
    ruta.write_text("observation_date,SP500\n2021-01-01,\n2021-01-04,3700.65\n2021-07-01,4319.94\n")
    cierres = cargar_sp500(ruta)
    assert cierres.index.tolist() == [pd.Timestamp("2021-01-04 21:00"), pd.Timestamp("2021-07-01 20:00")]
    assert cierres.tolist() == [3700.65, 4319.94]


def test_sp500_cubre_validacion_y_prueba_de_todos_los_folds():
    """El archivo de FRED tiene un cierre publicado antes de la primera validacion y llega al final de la prueba."""
    cierres = cargar_sp500()
    assert cierres.index[0] < pd.Timestamp(FOLDS[1]["val"][0])
    assert cierres.index[-1] >= pd.Timestamp(FOLDS[4]["test"][1])


def test_relacion_con_btc_a_mano():
    """BTC rinde +10%, -10%, +10%; el agente +5%, -10%, +5%.

    Desviaciones de BTC respecto a su media (0.0333): 0.0667, -0.1333, 0.0667; las del agente (media 0):
    0.05, -0.10, 0.05. Suma de productos = 0.02; suma de cuadrados: 0.02667 (BTC) y 0.015 (agente).
    Correlacion = 0.02 / raiz(0.02667 * 0.015) = 1. Beta = 0.02 / 0.02667 = 0.75.
    """
    indice = pd.date_range("2021-01-01", periods=4, freq="h")
    precios = pd.DataFrame({"close": [100.0, 110.0, 99.0, 108.9]}, index=indice)
    curva = pd.Series([1_000.0, 1_050.0, 945.0, 992.25], index=indice)
    relacion = relacion_con_btc(curva, precios)
    assert relacion["correlacion_btc"] == pytest.approx(1.0)
    assert relacion["beta_btc"] == pytest.approx(0.75)


def test_relacion_con_btc_de_un_agente_plano():
    """Si el agente nunca opera, su beta es 0 y su correlacion no esta definida."""
    indice = pd.date_range("2021-01-01", periods=4, freq="h")
    precios = pd.DataFrame({"close": [100.0, 110.0, 99.0, 108.9]}, index=indice)
    relacion = relacion_con_btc(pd.Series(CAPITAL, index=indice), precios)
    assert relacion["beta_btc"] == 0.0
    assert np.isnan(relacion["correlacion_btc"])


def test_exceso_sobre_benchmark():
    """Alfa = diferencia de retornos: 0.30 - 0.10 = 0.20 total y 0.25 - 0.05 = 0.20 anualizado."""
    alfa = exceso_sobre({"retorno_total": 0.30, "retorno_anualizado": 0.25},
                        {"retorno_total": 0.10, "retorno_anualizado": 0.05}, "btc")
    assert alfa == pytest.approx({"alfa_total_btc": 0.20, "alfa_anualizado_btc": 0.20})
