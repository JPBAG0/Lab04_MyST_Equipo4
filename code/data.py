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

# Protocolo de ventana expansiva del enunciado (3.6): fin de entrenamiento, validacion y prueba.
FOLDS: dict[int, dict[str, tuple[str, str]]] = {
    1: {"train": ("2017-08-17", "2021-12-31"), "val": ("2022-01-01", "2022-12-31"), "test": ("2023-01-01", "2023-12-31")},
    2: {"train": ("2017-08-17", "2022-12-31"), "val": ("2023-01-01", "2023-12-31"), "test": ("2024-01-01", "2024-12-31")},
    3: {"train": ("2017-08-17", "2023-12-31"), "val": ("2024-01-01", "2024-12-31"), "test": ("2025-01-01", "2025-12-31")},
    4: {"train": ("2017-08-17", "2024-12-31"), "val": ("2025-01-01", "2025-12-31"), "test": ("2026-01-01", "2026-04-30")},
}

VENTANA_LARGA = 168  # una semana de barras horarias; define el calentamiento de las variables
LIMITE_Z = 10.0  # recorte de las variables normalizadas


def cargar_precios(ruta: Path = RUTA_DATOS) -> pd.DataFrame:
    """Lee el CSV de Canvas y regresa OHLCV ordenado por fecha ascendente, sin fechas repetidas.

    La fecha sale de la columna Unix (el archivo mezcla milisegundos y microsegundos) y se
    redondea hacia abajo a la hora. No se rellenan las horas faltantes: la columna `hueco`
    marca las barras que llegan despues de un salto mayor a una hora.
    """
    crudo = pd.read_csv(ruta, skiprows=1)
    unix = crudo["Unix"].astype("int64")
    milisegundos = unix.where(unix < 10**14, unix // 1000)
    fecha = pd.to_datetime(milisegundos, unit="ms").dt.floor("h")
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
    precios["hueco"] = precios.index.to_series().diff() > pd.Timedelta(hours=1)
    return precios


def calcular_features(precios: pd.DataFrame) -> pd.DataFrame:
    """Regresa las variables de mercado; la fila t usa solo barras hasta t (ventanas hacia atras).

    Conjunto PROVISIONAL: el contenido definitivo se decide con el analisis de autocorrelacion,
    estacionariedad e informacion mutua de los folds de entrenamiento (3.2 y 3.8).
    """
    cierre = precios["close"]
    ret_1 = np.log(cierre / cierre.shift(1))
    hora = precios.index.hour
    features = pd.DataFrame(
        {
            "ret_1": ret_1,
            "ret_4": np.log(cierre / cierre.shift(4)),
            "ret_24": np.log(cierre / cierre.shift(24)),
            "vol_24": ret_1.rolling(24).std(),
            "vol_168": ret_1.rolling(VENTANA_LARGA).std(),
            "rango": np.log(precios["high"] / precios["low"]),
            "tendencia_168": np.log(cierre / cierre.rolling(VENTANA_LARGA).mean()),
            "volumen_rel": np.log(
                (precios["volumen_usdt"] + 1.0) / (precios["volumen_usdt"].rolling(VENTANA_LARGA).mean() + 1.0)
            ),
            "hora_sen": np.sin(2 * np.pi * hora / 24),
            "hora_cos": np.cos(2 * np.pi * hora / 24),
        },
        index=precios.index,
    )
    return features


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


def preparar_fold(precios: pd.DataFrame, fold: int) -> DatosFold:
    """Arma train, val y test del fold con variables normalizadas por el entrenamiento de ese fold."""
    features = calcular_features(precios).dropna()
    fechas = FOLDS[fold]
    inicio, fin = fechas["train"]
    normalizador = Normalizador.ajustar(features.loc[inicio:fin])
    tramos = {}
    for nombre, (inicio, fin) in fechas.items():
        observaciones = normalizador.transformar(features.loc[inicio:fin])
        tramos[nombre] = Tramo(precios=precios.loc[observaciones.index], observaciones=observaciones)
    return DatosFold(fold=fold, normalizador=normalizador, tramos=tramos)
