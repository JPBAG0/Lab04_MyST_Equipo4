"""Carga de BTCUSDT horario, variables causales, folds walk-forward y normalizacion por fold.

Regla del laboratorio (3.1): toda variable se calcula con informacion disponible en el momento
de la decision o antes, y los estadisticos de normalizacion salen solo del entrenamiento del fold.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
RUTA_DATOS = Path(__file__).resolve().parents[1] / "data" / "Binance_BTCUSDT_1h.csv"
# Serie SP500 de FRED (St. Louis Fed), descargada el 2026-11-29; solo se usa como benchmark (3.7).
RUTA_SP500 = Path(__file__).resolve().parents[1] / "data" / "SP500_FRED.csv"
HORA_CIERRE_NY = pd.Timedelta(hours=16)  # cierre de la bolsa de Nueva York, hora local

# Protocolo de ventana expansiva del enunciado (3.6): fin de entrenamiento, validacion y prueba.
FOLDS: dict[int, dict[str, tuple[str, str]]] = {
    1: {"train": ("2017-08-17", "2021-12-31"), "val": ("2022-01-01", "2022-12-31"), "test": ("2023-01-01", "2023-12-31")},
    2: {"train": ("2017-08-17", "2022-12-31"), "val": ("2023-01-01", "2023-12-31"), "test": ("2024-01-01", "2024-12-31")},
    3: {"train": ("2017-08-17", "2023-12-31"), "val": ("2024-01-01", "2024-12-31"), "test": ("2025-01-01", "2025-12-31")},
    4: {"train": ("2017-08-17", "2024-12-31"), "val": ("2025-01-01", "2025-12-31"), "test": ("2026-01-01", "2026-04-30")},
}

VENTANA_LARGA = 168  # una semana en horas; define el calentamiento de las variables
LIMITE_Z = 10.0  # recorte de las variables normalizadas
UNA_HORA = pd.Timedelta(hours=1)


def leer_csv_crudo(ruta: Path = RUTA_DATOS) -> pd.DataFrame:
    """Lee el CSV de Canvas tal cual y agrega `fecha_exacta` (desde Unix) y `fecha` (piso a la hora).

    El archivo mezcla milisegundos y microsegundos en la columna Unix; los valores de 10**14 o
    mas son microsegundos y se dividen entre 1,000.
    """
    crudo = pd.read_csv(ruta, skiprows=1)
    unix = crudo["Unix"].astype("int64")
    crudo["en_microsegundos"] = unix >= 10**14
    milisegundos = unix.where(~crudo["en_microsegundos"], unix // 1000)
    crudo["fecha_exacta"] = pd.to_datetime(milisegundos, unit="ms")
    crudo["fecha"] = crudo["fecha_exacta"].dt.floor("h")
    return crudo


def auditar_datos(crudo: pd.DataFrame) -> dict[str, object]:
    """Cuantifica los problemas del CSV crudo que la limpieza de `cargar_precios` resuelve o marca."""
    columnas = ["Open", "High", "Low", "Close", "Volume BTC", "Volume USDT", "tradecount"]
    repetidas = crudo[crudo["fecha"].duplicated(keep=False)]
    grupos_distintos = int((repetidas.groupby("fecha")[columnas].nunique() > 1).any(axis=1).sum())
    barras = crudo.drop_duplicates("fecha").set_index("fecha").sort_index()
    unicas = barras.index
    calendario = pd.date_range(unicas[0], unicas[-1], freq="h")
    faltantes = calendario.difference(unicas)
    saltos = unicas.to_series().diff()
    huecos = saltos[saltos > UNA_HORA] / UNA_HORA - 1
    # Distancia entre la apertura de t y el cierre de t-1 en barras consecutivas: sostiene llenar en la apertura.
    salto_apertura = (barras["Open"] / barras["Close"].shift(1) - 1.0).abs()[saltos == UNA_HORA]
    return {
        "filas_crudas": len(crudo),
        "marcas_en_microsegundos": int(crudo["en_microsegundos"].sum()),
        "marcas_fuera_de_la_hora": int((crudo["fecha_exacta"] != crudo["fecha"]).sum()),
        "filas_repetidas_excedentes": int(crudo["fecha"].duplicated().sum()),
        "fechas_repetidas_con_valores_distintos": grupos_distintos,
        "barras_unicas": len(unicas),
        "horas_en_calendario": len(calendario),
        "horas_faltantes": len(faltantes),
        "horas_faltantes_por_ano": pd.Series(faltantes.year).value_counts().sort_index().to_dict(),
        "faltantes_a_las_00h": int((faltantes.hour == 0).sum()),
        "faltantes_a_las_00h_por_ano": pd.Series(faltantes[faltantes.hour == 0].year).value_counts().sort_index().to_dict(),
        "huecos": len(huecos),
        "hueco_mas_largo_horas": int(huecos.max()),
        "primera_hora_del_hueco_mas_largo": huecos.idxmax() - huecos.max() * UNA_HORA,
        "barras_volumen_cero": int((barras["Volume USDT"] == 0).sum()),
        "salto_apertura_vs_cierre_previo_mediana": float(salto_apertura.median()),
        "salto_apertura_vs_cierre_previo_p99": float(salto_apertura.quantile(0.99)),
        "barras_ohlc_incoherentes": int(
            (
                (crudo["High"] < crudo[["Open", "Close"]].max(axis=1))
                | (crudo["Low"] > crudo[["Open", "Close"]].min(axis=1))
            ).sum()
        ),
    }


def cargar_precios(ruta: Path = RUTA_DATOS) -> pd.DataFrame:
    """Lee el CSV de Canvas y regresa OHLCV ordenado por fecha ascendente, sin fechas repetidas.

    Las fechas repetidas traen valores identicos (lo verifica `auditar_datos`), asi que conservar
    cualquiera de las copias es equivalente. No se rellenan las horas faltantes: inventar barras
    permitiria al entorno operar a precios que nunca existieron. La columna `hueco` marca las
    barras que llegan despues de un salto mayor a una hora.
    """
    crudo = leer_csv_crudo(ruta)
    fecha = crudo["fecha"]
    precios = pd.DataFrame(
        {
            "open": crudo["Open"].to_numpy(float),
            "high": crudo["High"].to_numpy(float),
            "low": crudo["Low"].to_numpy(float),
            "close": crudo["Close"].to_numpy(float),
            "volumen_usdt": crudo["Volume USDT"].to_numpy(float),
            "operaciones": crudo["tradecount"].to_numpy(float),
        },
        index=pd.DatetimeIndex(fecha, name="fecha"),
    )
    precios = precios[~precios.index.duplicated(keep="last")].sort_index()
    precios["hueco"] = precios.index.to_series().diff() > UNA_HORA
    return precios


def cargar_sp500(ruta: Path = RUTA_SP500) -> pd.Series:
    """Cierres diarios del S&P 500 indexados por la hora UTC en que se publican.

    Solo sirve para el benchmark de indexar (3.7): nunca entra al estado del agente, que se construye
    solo con el CSV de Canvas (3.1). Los dias sin cotizacion (feriados de EE. UU.) vienen vacios y se
    descartan. Cada cierre se fecha a las 16:00 de Nueva York convertidas a UTC (20:00 en horario de
    verano, 21:00 en invierno), asi `evaluate.indexar` nunca usa un cierre antes de que exista.
    """
    crudo = pd.read_csv(ruta).dropna(subset=["SP500"])
    local = pd.to_datetime(crudo["observation_date"]) + HORA_CIERRE_NY
    publicacion = local.dt.tz_localize("America/New_York").dt.tz_convert("UTC").dt.tz_localize(None)
    return pd.Series(crudo["SP500"].to_numpy(float), index=pd.DatetimeIndex(publicacion, name="fecha"), name="sp500")


def cierre_hace(cierre: pd.Series, horas: int) -> pd.Series:
    """Ultimo cierre conocido `horas` horas antes de cada fila (busqueda hacia atras, causal)."""
    pasado = cierre.asof(cierre.index - pd.Timedelta(hours=horas))
    return pd.Series(pasado.to_numpy(), index=cierre.index)


def retornos_horarios(precios: pd.DataFrame) -> pd.Series:
    """Log-retorno cierre a cierre solo entre barras separadas por exactamente una hora; NaN tras un hueco."""
    cierre = precios["close"]
    contigua = precios.index.to_series().diff() == UNA_HORA
    return np.log(cierre / cierre.shift(1)).where(contigua)


def promedio_movil(serie: pd.Series, horas: int) -> pd.Series:
    """Promedio en las ultimas `horas` horas de calendario; exige al menos la mitad de las observaciones."""
    return serie.rolling(f"{horas}h", min_periods=horas // 2).mean()


def desviacion_movil(serie: pd.Series, horas: int) -> pd.Series:
    """Desviacion estandar en las ultimas `horas` horas de calendario, con el mismo minimo de datos."""
    return serie.rolling(f"{horas}h", min_periods=horas // 2).std()


def maximo_movil(serie: pd.Series, horas: int) -> pd.Series:
    """Maximo en las ultimas `horas` horas de calendario, con el mismo minimo de datos."""
    return serie.rolling(f"{horas}h", min_periods=horas // 2).max()


# Familias de variables, para el analisis por fold y la ablacion (pregunta 7 de la seccion 4).
FAMILIAS: dict[str, list[str]] = {
    "retorno": ["ret_1", "ret_4", "ret_24", "ret_72", "ret_168"],
    "volatilidad": ["vol_24", "vol_168", "rango", "parkinson_24", "ratio_vol"],
    "tendencia": ["tendencia_168", "dist_max_168", "rsi_14"],
    "actividad": ["volumen_rel", "operaciones_rel"],
    "calendario": ["hora_sen", "hora_cos"],
}
# Contenido del estado de informacion: las variables aceptadas por la regla de
# analisis_variables.proponer_estado con el train del fold 1 (artifacts/feature_selection.csv),
# en el orden de FAMILIAS. Fuera: hora_sen y hora_cos (MI bajo el piso), vol_24 (|Spearman| 0.97
# con parkinson_24), tendencia_168 (0.87 con ret_72) y operaciones_rel (0.90 con volumen_rel).
VARIABLES_ESTADO = [
    "ret_1", "ret_4", "ret_24", "ret_72", "ret_168",
    "vol_168", "rango", "parkinson_24", "ratio_vol",
    "dist_max_168", "rsi_14",
    "volumen_rel",
]


def calcular_variables(precios: pd.DataFrame) -> pd.DataFrame:
    """Regresa todas las variables candidatas; la fila t usa solo barras hasta t (ventanas hacia atras).

    Las ventanas se miden en horas de calendario, no en filas: desde abril de 2025 el archivo
    omite casi a diario la barra de las 00:00, y una ventana de 24 filas abarcaria 25 horas o mas
    en validacion y prueba pero 24 en entrenamiento. La volatilidad usa solo retornos entre barras
    consecutivas, para que un salto sobre un hueco no se cuente como un retorno horario.
    """
    cierre = precios["close"]
    ret_horario = retornos_horarios(precios)
    log_rango = np.log(precios["high"] / precios["low"])
    volumen, operaciones = precios["volumen_usdt"], precios["operaciones"]
    vol_24 = desviacion_movil(ret_horario, 24)
    vol_168 = desviacion_movil(ret_horario, VENTANA_LARGA)
    ganancia_media = promedio_movil(ret_horario.clip(lower=0.0), 14)
    perdida_media = promedio_movil((-ret_horario).clip(lower=0.0), 14)
    hora = precios.index.hour
    variables = {
        **{f"ret_{h}": np.log(cierre / cierre_hace(cierre, h)) for h in (1, 4, 24, 72, 168)},
        "vol_24": vol_24,
        "vol_168": vol_168,
        "rango": log_rango,
        # Parkinson (1980): volatilidad con maximo y minimo, mas eficiente que cierre a cierre.
        "parkinson_24": np.sqrt(promedio_movil(log_rango**2, 24) / (4.0 * np.log(2.0))),
        "ratio_vol": np.log(vol_24 / vol_168),
        "tendencia_168": np.log(cierre / promedio_movil(cierre, VENTANA_LARGA)),
        "dist_max_168": np.log(cierre / maximo_movil(precios["high"], VENTANA_LARGA)),
        # RSI de Cutler (promedios simples) de 14 horas, centrado en cero: rango [-0.5, 0.5].
        "rsi_14": ganancia_media / (ganancia_media + perdida_media) - 0.5,
        "volumen_rel": np.log((volumen + 1.0) / (promedio_movil(volumen, VENTANA_LARGA) + 1.0)),
        "operaciones_rel": np.log((operaciones + 1.0) / (promedio_movil(operaciones, VENTANA_LARGA) + 1.0)),
        "hora_sen": np.sin(2 * np.pi * hora / 24),
        "hora_cos": np.cos(2 * np.pi * hora / 24),
    }
    orden = [nombre for familia in FAMILIAS.values() for nombre in familia]
    return pd.DataFrame(variables, index=precios.index)[orden]


def calcular_features(precios: pd.DataFrame) -> pd.DataFrame:
    """Variables del estado de informacion (VARIABLES_ESTADO), causales como en `calcular_variables`."""
    return calcular_variables(precios)[VARIABLES_ESTADO]


@dataclass(frozen=True)
class Normalizador:
    """Media y desviacion estandar del entrenamiento de un fold, congeladas."""

    media: pd.Series
    desviacion: pd.Series

    @classmethod
    def ajustar(cls, features_train: pd.DataFrame) -> "Normalizador":
        """Calcula los estadisticos solo con las filas de entrenamiento."""
        return cls(media=features_train.mean(), desviacion=features_train.std().replace(0.0, 1.0))

    def transformar(self, features: pd.DataFrame) -> pd.DataFrame:
        """Aplica (x - media) / desviacion y recorta a +-LIMITE_Z, sin recalcular nada."""
        return ((features - self.media) / self.desviacion).clip(-LIMITE_Z, LIMITE_Z)


@dataclass(frozen=True)
class Tramo:
    """Precios y observaciones normalizadas de un tramo (train, val o test), alineados fila a fila."""

    precios: pd.DataFrame
    observaciones: pd.DataFrame


@dataclass(frozen=True)
class DatosFold:
    """Los tres tramos de un fold y el normalizador con el que se construyeron."""

    fold: int
    normalizador: Normalizador
    tramos: dict[str, Tramo]


CON_CREENCIA = False  # agrega creencia_vol y creencia_incertidumbre (code/creencia.py) al estado


def preparar_fold(precios: pd.DataFrame, fold: int, con_creencia: bool = CON_CREENCIA) -> DatosFold:
    """Arma train, val y test del fold con variables normalizadas por el entrenamiento de ese fold."""
    features = calcular_features(precios)
    if con_creencia:
        from creencia import calcular_creencia  # importacion local: creencia.py usa funciones de este modulo

        features = features.join(calcular_creencia(precios))
    features = features.dropna()
    fechas = FOLDS[fold]
    inicio, fin = fechas["train"]
    normalizador = Normalizador.ajustar(features.loc[inicio:fin])
    tramos = {}
    for nombre, (inicio, fin) in fechas.items():
        observaciones = normalizador.transformar(features.loc[inicio:fin])
        tramos[nombre] = Tramo(precios=precios.loc[observaciones.index], observaciones=observaciones)
    return DatosFold(fold=fold, normalizador=normalizador, tramos=tramos)
