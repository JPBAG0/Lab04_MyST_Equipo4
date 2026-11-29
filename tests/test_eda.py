"""Pruebas del fechado de regimenes y de la conclusion de estacionariedad (eda.py)."""
import numpy as np
import pandas as pd

from eda import conclusion_estacionariedad, fases_de_mercado, puntos_de_giro


def _serie_por_tramos(tramos: list[tuple[float, int]], inicio: float = 100.0) -> pd.Series:
    """Cierre diario que avanza en linea recta (en log) hasta cada precio objetivo en el numero de dias dado."""
    valores = [np.log(inicio)]
    for objetivo, dias in tramos:
        valores.extend(np.linspace(valores[-1], np.log(objetivo), dias + 1)[1:])
    return pd.Series(np.exp(valores), index=pd.date_range("2020-01-01", periods=len(valores), freq="D"))


def test_fechado_de_ciclos_a_mano():
    """Sube 200 dias a 200, baja 150 a 120 y sube 200 a 300: un pico en el dia 200 y un valle en el 350."""
    diaria = _serie_por_tramos([(200.0, 200), (120.0, 150), (300.0, 200)])
    puntos = puntos_de_giro(diaria)
    assert puntos == [(diaria.index[200], "pico"), (diaria.index[350], "valle")]
    fases = fases_de_mercado(diaria, puntos)
    assert fases["tipo"].tolist() == ["alcista", "bajista", "alcista"]


def test_rebote_corto_o_pequeno_no_es_un_regimen():
    """Un rebote de 10% en una caida larga no supera la amplitud minima de 20% y se absorbe en la fase."""
    diaria = _serie_por_tramos([(200.0, 200), (100.0, 120), (110.0, 30), (60.0, 150), (150.0, 200)])
    tipos = [tipo for _, tipo in puntos_de_giro(diaria)]
    assert tipos == ["pico", "valle"]


def test_conclusion_de_estacionariedad():
    """ADF rechaza y KPSS no -> estacionaria; al reves -> no estacionaria; si coinciden -> ambigua."""
    assert conclusion_estacionariedad(adf_p=0.001, kpss_p=0.10) == "estacionaria"
    assert conclusion_estacionariedad(adf_p=0.80, kpss_p=0.01) == "no estacionaria"
    assert conclusion_estacionariedad(adf_p=0.001, kpss_p=0.01) == "ambigua"
    assert conclusion_estacionariedad(adf_p=0.80, kpss_p=0.10) == "ambigua"
