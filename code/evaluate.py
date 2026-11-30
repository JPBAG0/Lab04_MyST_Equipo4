"""Recorrido de politicas, lineas base, curva de capital, metricas y benchmarks (3.5 y 3.7)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from env import LARGO, PLANO, TradingEnv
from reward import COSTO_POR_LADO, pnl_operacion

UN_ANO = pd.Timedelta(days=365)  # el mercado opera de forma continua, 24 x 365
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


def bitacora_comprar_y_mantener(
    precios: pd.DataFrame, capital_inicial: float, costo: float = COSTO_POR_LADO
) -> pd.DataFrame:
    """Benchmark como una sola operacion larga con todo el capital y la misma contabilidad que el entorno.

    Misma convencion de ejecucion que el agente: la decision se toma con la barra 0 y se compra en la
    apertura de la barra 1; se vende en el cierre de la ultima barra. Costo por lado sobre el nocional
    de entrada y el de salida (reward.pnl_operacion).
    """
    entrada, salida = precios["open"].iloc[1], precios["close"].iloc[-1]
    bruto, costos, neto = pnl_operacion(1, entrada, salida, capital_inicial, costo)
    ultima = len(precios) - 1
    return pd.DataFrame(
        [
            {
                "fecha_entrada": precios.index[1],
                "fecha_salida": precios.index[ultima],
                "razon_salida": "fin_datos",
                "lado": 1,
                "precio_entrada": entrada,
                "precio_salida": salida,
                "tamano": capital_inicial / entrada,
                "nocional": capital_inicial,
                "pnl_bruto": bruto,
                "costos": costos,
                "pnl_neto": neto,
                "duracion_barras": ultima,
                "ambigua": False,
                "indice_entrada": 1,
                "indice_salida": ultima,
            }
        ]
    )


def comprar_y_mantener(precios: pd.DataFrame, capital_inicial: float, costo: float = COSTO_POR_LADO) -> pd.Series:
    """Curva horaria del benchmark comprar y mantener; empieza en `capital_inicial` como la del agente."""
    bitacora = bitacora_comprar_y_mantener(precios, capital_inicial, costo)
    return curva_horaria(bitacora, precios, capital_inicial).rename("comprar_y_mantener")


def precios_de_indice(cierres_indice: pd.Series, fechas: pd.DatetimeIndex) -> pd.DataFrame:
    """Lleva los cierres de un indice externo a la rejilla horaria con el ultimo cierre ya publicado.

    `cierres_indice` debe estar indexado por la hora UTC en que se publica cada cierre (para el S&P 500,
    20:00 UTC en horario de verano de EE. UU. y 21:00 en invierno); asi ninguna hora usa un cierre futuro.
    Apertura y cierre son el mismo valor porque el indice no cotiza en la rejilla horaria de BTC.
    """
    valores = cierres_indice.sort_index().asof(fechas).to_numpy(float)
    if np.isnan(valores[1]):
        raise ValueError("el indice no tiene un cierre publicado antes de la primera compra")
    return pd.DataFrame({"open": valores, "close": valores}, index=fechas)


def indexar(cierres_indice: pd.Series, precios: pd.DataFrame, capital_inicial: float,
            costo: float = COSTO_POR_LADO) -> tuple[pd.DataFrame, pd.Series]:
    """Benchmark de indexar a un indice externo (S&P 500) en las mismas fechas y con el mismo costo.

    Misma operacion unica que comprar y mantener BTC, sobre los cierres del indice llevados a la
    rejilla horaria de `precios`. Regresa (bitacora, curva horaria) para medirlo con `metricas` igual
    que a los demas.
    """
    del_indice = precios_de_indice(cierres_indice, precios.index)
    bitacora = bitacora_comprar_y_mantener(del_indice, capital_inicial, costo)
    return bitacora, curva_horaria(bitacora, del_indice, capital_inicial).rename("indexar")


def anos_calendario(indice: pd.DatetimeIndex) -> float:
    """Anos de calendario entre la primera y la ultima marca (no el numero de filas, por los huecos)."""
    return (indice[-1] - indice[0]) / UN_ANO


def metricas(curva: pd.Series, bitacora: pd.DataFrame) -> dict[str, float]:
    """Calcula las metricas del enunciado (3.7) con tasa libre de riesgo cero.

    La anualizacion usa el tiempo de calendario de la curva: con huecos en los datos, contar filas
    como horas subestima los anos. Las barras por ano para escalar la volatilidad son las barras
    observadas entre los anos de calendario, de modo que media y varianza se escalan igual.
    """
    retornos = curva.pct_change().dropna()
    anos = anos_calendario(curva.index)
    barras_por_ano = len(retornos) / anos
    total = curva.iloc[-1] / curva.iloc[0] - 1.0
    anualizado = (1.0 + total) ** (1.0 / anos) - 1.0
    volatilidad = retornos.std() * np.sqrt(barras_por_ano)
    bajada = np.sqrt((retornos.clip(upper=0.0) ** 2).mean()) * np.sqrt(barras_por_ano)
    media_anual = retornos.mean() * barras_por_ano
    drawdown = (curva / curva.cummax() - 1.0).min()
    hay = len(bitacora) > 0
    if hay:
        horas = (bitacora["fecha_salida"] - bitacora["fecha_entrada"]) / pd.Timedelta(hours=1) + 1.0
        negociado = (bitacora["nocional"] + bitacora["tamano"] * bitacora["precio_salida"]).sum()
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
        "duracion_media_horas": horas.mean() if hay else np.nan,
        # Rotacion: valor negociado (compras mas ventas) entre el capital medio, por ano.
        "rotacion_anual": negociado / curva.mean() / anos if hay else 0.0,
        "operaciones": float(len(bitacora)),
    }


def relacion_con_btc(curva: pd.Series, precios: pd.DataFrame) -> dict[str, float]:
    """Correlacion y beta de los retornos horarios de la curva contra los de BTC en el mismo tramo (3.9.3).

    Incluye las horas sin posicion (retorno 0), porque la pregunta es si el resultado del agente se
    explica por la exposicion a BTC. Una correlacion alta con beta menor a 1 es lo que produciria una
    posicion larga mantenida solo una fraccion del tiempo (un largo filtrado).
    """
    retornos = pd.concat([curva.pct_change(), precios["close"].pct_change()], axis=1, keys=["agente", "btc"]).dropna()
    covarianza = retornos.cov().loc["agente", "btc"]
    sin_variacion = retornos["agente"].std() == 0.0  # agente que nunca opera: correlacion no definida
    return {
        "correlacion_btc": np.nan if sin_variacion else retornos["agente"].corr(retornos["btc"]),
        "beta_btc": covarianza / retornos["btc"].var(),
    }


def exceso_sobre(estrategia: dict[str, float], benchmark: dict[str, float], nombre: str) -> dict[str, float]:
    """Retorno en exceso (alfa) de la estrategia sobre un benchmark, total y anualizado."""
    return {
        f"alfa_total_{nombre}": estrategia["retorno_total"] - benchmark["retorno_total"],
        f"alfa_anualizado_{nombre}": estrategia["retorno_anualizado"] - benchmark["retorno_anualizado"],
    }


def evaluar(env: TradingEnv, politica: Politica, precios: pd.DataFrame, semilla: int) -> tuple[dict, pd.DataFrame, pd.Series]:
    """Recorre el tramo y regresa (metricas, bitacora, curva de capital horaria)."""
    bitacora = recorrer(env, politica, semilla)
    curva = curva_horaria(bitacora, precios, env.p.capital_inicial)
    return metricas(curva, bitacora), bitacora, curva
