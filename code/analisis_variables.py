"""Relacion entre variables candidatas y retorno futuro por fold -> artifacts/feature_analysis_fold_k.csv (3.8).

Todo se calcula solo con el tramo de entrenamiento del fold:
- Las variables son causales (ventanas hacia atras), asi que calcularlas sobre la serie completa y
  luego recortar al train da el mismo valor que calcularlas solo con el train.
- El objetivo (retorno futuro) se calcula sobre los precios YA RECORTADOS al fin del train. Las
  ultimas filas cuyo horizonte cae despues del fin del train quedan en NaN y se descartan: ningun
  precio de validacion o prueba entra al analisis.

Piso de la informacion mutua: con 40 a 65 mil filas autocorrelacionadas y un objetivo de 24 horas
que se traslapa, el estimador kNN de MI esta sesgado hacia arriba. Una permutacion simple
destruiria esa autocorrelacion y daria un piso demasiado bajo. Se usan desplazamientos circulares
del objetivo (al menos 30 dias), que conservan la autocorrelacion de ambas series y solo rompen su
alineacion; el piso es el percentil 95 de la MI bajo esos desplazamientos.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.feature_selection import mutual_info_regression
from statsmodels.tsa.stattools import acf

from data import FAMILIAS, FOLDS, SEED, VARIABLES_ESTADO, calcular_variables, preparar_fold
from eda import AZUL, ESTILO, NARANJA, TINTA_2, adf_y_kpss

HORIZONTES_OBJETIVO = (1, 24)  # 1 h y el horizonte de la operacion en el entorno
DESPLAZAMIENTOS = 50
DESPLAZAMIENTO_MINIMO = 24 * 30
VECINOS_MI = 3
REZAGOS_ACF = (1, 24, 168)
UMBRAL_REDUNDANCIA = 0.85  # |Spearman| a partir del cual dos variables se consideran la misma informacion
# El estado se elige con el entrenamiento del fold 1 (2017-08 a 2021-12), que esta contenido en el de
# todos los folds: la seleccion no usa datos de validacion o prueba de ninguno. Usar los cuatro folds
# filtraria 2022 y 2023 (validacion y prueba del fold 1) a traves del entrenamiento del fold 4.
FOLD_SELECCION = 1


def retorno_futuro(precios: pd.DataFrame, horas: int) -> pd.Series:
    """log(cierre en t + horas / cierre en t), solo si existe la barra exacta t + horas dentro de `precios`."""
    cierre = precios["close"]
    futuro = cierre.reindex(cierre.index + pd.Timedelta(hours=horas)).to_numpy()
    return pd.Series(np.log(futuro / cierre.to_numpy()), index=cierre.index)


def objetivos(precios_train: pd.DataFrame) -> pd.DataFrame:
    """Retorno futuro con signo a 1 y 24 horas y su valor absoluto a 24 horas (magnitud del movimiento)."""
    tabla = {f"ret_fut_{h}": retorno_futuro(precios_train, h) for h in HORIZONTES_OBJETIVO}
    tabla["abs_ret_fut_24"] = tabla["ret_fut_24"].abs()
    return pd.DataFrame(tabla)


def persistencia_y_estacionariedad(serie: pd.Series) -> dict[str, float | str | bool]:
    """ACF en los rezagos de REZAGOS_ACF (horas = filas) y pruebas ADF y KPSS de la variable."""
    rezago_max = max(REZAGOS_ACF)
    valores = acf(serie.to_numpy(), nlags=rezago_max, missing="conservative")
    return {**{f"acf_{k}": valores[k] for k in REZAGOS_ACF}, **adf_y_kpss(serie)}


def desplazamientos_circulares(n: int, rng: np.random.Generator) -> np.ndarray:
    """Desplazamientos aleatorios entre DESPLAZAMIENTO_MINIMO y n - DESPLAZAMIENTO_MINIMO filas."""
    return rng.integers(DESPLAZAMIENTO_MINIMO, n - DESPLAZAMIENTO_MINIMO, size=DESPLAZAMIENTOS)


def informacion_mutua(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """MI kNN (Kraskov) de cada columna de x con y, en nats, con semilla fija."""
    return mutual_info_regression(x, y, n_neighbors=VECINOS_MI, random_state=SEED, n_jobs=-1)


def correlacion_por_columna(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Correlacion de Pearson de cada columna de x con y."""
    xc = x - x.mean(axis=0)
    yc = y - y.mean()
    return (xc * yc[:, None]).sum(axis=0) / np.sqrt((xc**2).sum(axis=0) * (yc**2).sum())


def dependencia_con_objetivo(x: pd.DataFrame, y: pd.Series, nombre: str, rng: np.random.Generator) -> pd.DataFrame:
    """Pearson, Spearman y MI de cada variable con el objetivo, y sus pisos bajo desplazamientos circulares."""
    valores, objetivo = x.to_numpy(), y.to_numpy()
    rangos_x, rangos_y = x.rank().to_numpy(), y.rank().to_numpy()
    mi = informacion_mutua(valores, objetivo)
    spearman = correlacion_por_columna(rangos_x, rangos_y)
    nulos_mi, nulos_spearman = [], []
    for k in desplazamientos_circulares(len(y), rng):
        nulos_mi.append(informacion_mutua(valores, np.roll(objetivo, k)))
        nulos_spearman.append(np.abs(correlacion_por_columna(rangos_x, np.roll(rangos_y, k))))
    piso_mi = np.percentile(nulos_mi, 95, axis=0)
    piso_spearman = np.percentile(nulos_spearman, 95, axis=0)
    return pd.DataFrame(
        {
            f"pearson_{nombre}": correlacion_por_columna(valores, objetivo),
            f"spearman_{nombre}": spearman,
            f"spearman_piso95_{nombre}": piso_spearman,
            f"mi_{nombre}": mi,
            f"mi_piso95_{nombre}": piso_mi,
            f"mi_sobre_piso_{nombre}": mi / piso_mi,
        },
        index=x.columns,
    )


def redundancia(x: pd.DataFrame) -> pd.DataFrame:
    """Para cada variable, la otra variable con mayor |Spearman| y ese valor."""
    correlaciones = x.corr(method="spearman").abs()
    correlaciones = correlaciones.where(~np.eye(len(correlaciones), dtype=bool))
    return pd.DataFrame(
        {"mas_parecida": correlaciones.idxmax(), "spearman_mas_parecida": correlaciones.max()}
    )


def analizar_fold(variables: pd.DataFrame, precios: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Tabla por variable del entrenamiento del fold: persistencia, estacionariedad, dependencia y redundancia."""
    inicio, fin = FOLDS[fold]["train"]
    tabla_objetivos = objetivos(precios.loc[inicio:fin])
    datos = variables.loc[inicio:fin].join(tabla_objetivos).dropna()
    x = datos[variables.columns]
    rng = np.random.default_rng(SEED + fold)
    familia = {nombre: f for f, nombres in FAMILIAS.items() for nombre in nombres}
    tabla = pd.DataFrame(
        {
            "familia": [familia[v] for v in x.columns],
            "en_estado_actual": [v in VARIABLES_ESTADO for v in x.columns],
            "observaciones": len(x),
        },
        index=x.columns,
    )
    tabla = tabla.join(pd.DataFrame({v: persistencia_y_estacionariedad(x[v]) for v in x.columns}).T)
    for objetivo in tabla_objetivos.columns:
        tabla = tabla.join(dependencia_con_objetivo(x, datos[objetivo], objetivo, rng))
    tabla = tabla.join(redundancia(x))
    tabla.insert(0, "fold", fold)
    tabla.insert(1, "fin_train", fin)
    tabla.insert(2, "ultima_fila_usada", x.index[-1])
    return tabla.rename_axis("variable").reset_index()


def correlacion_maxima_entre_folds(variables: pd.DataFrame, folds: list[int]) -> pd.DataFrame:
    """|Spearman| entre cada par de variables, el maximo sobre los entrenamientos de los folds dados."""
    matrices = [
        variables.loc[FOLDS[fold]["train"][0] : FOLDS[fold]["train"][1]].dropna().corr(method="spearman").abs()
        for fold in folds
    ]
    return pd.concat(matrices).groupby(level=0).max().loc[variables.columns, variables.columns]


def proponer_estado(tablas: dict[int, pd.DataFrame], variables: pd.DataFrame) -> pd.DataFrame:
    """Regla de seleccion reproducible sobre los folds de `tablas`: relevancia y luego redundancia codiciosa.

    1. Relevante: en cada fold, la MI supera su piso del 95% en al menos uno de los objetivos.
    2. En orden de MI media sobre el piso (promedio en folds y objetivos), se acepta una variable
       relevante si su |Spearman| con todas las ya aceptadas es menor a UMBRAL_REDUNDANCIA en
       todos los folds.
    """
    largo = pd.concat(tablas.values())
    columnas_mi = [c for c in largo.columns if c.startswith("mi_sobre_piso_")]
    por_fold = largo.set_index(["variable", "fold"])[columnas_mi]
    resumen = pd.DataFrame(
        {
            "folds_relevante": (por_fold.max(axis=1) > 1.0).groupby(level=0).sum(),
            "mi_sobre_piso_medio": por_fold.mean(axis=1).groupby(level=0).mean(),
            "spearman_ret_fut_24_medio": largo.groupby("variable")["spearman_ret_fut_24"].mean(),
            "spearman_abs_ret_fut_24_medio": largo.groupby("variable")["spearman_abs_ret_fut_24"].mean(),
        }
    ).sort_values("mi_sobre_piso_medio", ascending=False)
    correlacion = correlacion_maxima_entre_folds(variables, list(tablas))
    aceptadas: list[str] = []
    motivos = {}
    for variable, fila in resumen.iterrows():
        if fila["folds_relevante"] < len(tablas):
            motivos[variable] = f"no supera el piso de MI en {len(tablas) - int(fila['folds_relevante'])} fold(s)"
            continue
        parecida = correlacion.loc[variable, aceptadas].idxmax() if aceptadas else None
        if parecida is not None and correlacion.loc[variable, parecida] >= UMBRAL_REDUNDANCIA:
            motivos[variable] = f"redundante con {parecida} (|Spearman| {correlacion.loc[variable, parecida]:.2f})"
            continue
        aceptadas.append(variable)
        motivos[variable] = "relevante y no redundante"
    familia = {nombre: f for f, nombres in FAMILIAS.items() for nombre in nombres}
    resumen.insert(0, "familia", [familia[v] for v in resumen.index])
    resumen.insert(1, "en_estado_actual", [v in VARIABLES_ESTADO for v in resumen.index])
    resumen["propuesta"] = [v in aceptadas for v in resumen.index]
    resumen["motivo"] = [motivos[v] for v in resumen.index]
    return resumen.rename_axis("variable").reset_index()


def seleccion_por_fold(tablas: dict[int, pd.DataFrame], variables: pd.DataFrame) -> pd.DataFrame:
    """Aplica la regla con el entrenamiento de un solo fold a la vez, para medir su estabilidad."""
    elegidas = {
        f"fold_{fold}": proponer_estado({fold: tabla}, variables).set_index("variable")["propuesta"]
        for fold, tabla in tablas.items()
    }
    tabla = pd.DataFrame(elegidas)
    tabla["igual_en_todos"] = tabla.nunique(axis=1) == 1
    return tabla.rename_axis("variable").reset_index()


def desplazamiento_normalizado(precios: pd.DataFrame) -> pd.DataFrame:
    """Media y desviacion de cada variable del estado ya normalizada, por fold y tramo.

    El normalizador se ajusta con el train de cada fold (media 0 y desviacion 1 ahi); en validacion
    y prueba se aplica congelado. Una media lejos de 0 o una desviacion lejos de 1 en prueba indica
    que el periodo de prueba cae fuera de lo que el train considera normal (cambio de regimen).
    """
    filas = []
    for fold in FOLDS:
        for tramo, datos in preparar_fold(precios, fold).tramos.items():
            z = datos.observaciones
            for variable in z.columns:
                filas.append({"fold": fold, "tramo": tramo, "variable": variable, "media_z": z[variable].mean(),
                              "desviacion_z": z[variable].std(), "frac_negativa": (z[variable] < 0).mean()})
    return pd.DataFrame(filas)


def graficar_seleccion(resumen: pd.DataFrame, ruta: Path) -> None:
    """Barras de MI media sobre el piso por variable; las descartadas llevan su motivo escrito."""
    orden = resumen.sort_values("mi_sobre_piso_medio")
    colores = [AZUL if propuesta else TINTA_2 for propuesta in orden["propuesta"]]
    with plt.rc_context(ESTILO):
        figura, eje = plt.subplots(figsize=(10, 6.5))
        eje.barh(orden["variable"], orden["mi_sobre_piso_medio"], color=colores, height=0.7)
        eje.axvline(1.0, color=NARANJA, linewidth=2, label="piso: percentil 95 bajo desplazamientos circulares")
        for posicion, fila in enumerate(orden.itertuples()):
            if not fila.propuesta:
                eje.annotate(fila.motivo, (max(fila.mi_sobre_piso_medio, 1.0), posicion), xytext=(4, 0),
                             textcoords="offset points", va="center", fontsize=8, color=TINTA_2)
        eje.set_title(f"Seleccion del estado: informacion mutua con el retorno futuro (train del fold {FOLD_SELECCION})")
        eje.set_xlabel("MI / piso (promedio sobre los tres objetivos; 1 = piso)")
        eje.set_ylabel("Variable")
        eje.legend(handles=[Patch(color=AZUL, label="en el estado"), Patch(color=TINTA_2, label="descartada"),
                            eje.lines[0]], loc="lower right")
        eje.grid(axis="y", visible=False)
        figura.tight_layout()
        figura.savefig(ruta, dpi=150)
        plt.close(figura)


def generar_analisis_variables(precios: pd.DataFrame, carpeta: Path) -> dict[int, pd.DataFrame]:
    """Escribe feature_analysis_fold_k.csv, la propuesta de estado y su figura; regresa las tablas por fold."""
    variables = calcular_variables(precios)
    tablas = {}
    for fold in FOLDS:
        tablas[fold] = analizar_fold(variables, precios, fold)
        tablas[fold].to_csv(carpeta / f"feature_analysis_fold_{fold}.csv", index=False)
    resumen = proponer_estado({FOLD_SELECCION: tablas[FOLD_SELECCION]}, variables)
    resumen.to_csv(carpeta / "feature_selection.csv", index=False)
    seleccion_por_fold(tablas, variables).to_csv(carpeta / "feature_selection_por_fold.csv", index=False)
    desplazamiento_normalizado(precios).to_csv(carpeta / "feature_shift.csv", index=False)
    graficar_seleccion(resumen, carpeta / "feature_selection.png")
    return tablas
