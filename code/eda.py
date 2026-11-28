"""Analisis exploratorio de BTCUSDT sobre datos de entrenamiento -> artifacts/btcusdt_eda.pdf (3.8).

Todo se calcula solo con barras hasta el fin del entrenamiento del fold 4 (2024-12-31), salvo la
auditoria del archivo, que describe la calidad del CSV completo y no ajusta nada.

Los regimenes son DESCRIPTIVOS: sus puntos de giro usan una ventana centrada (mira hacia adelante),
por lo que nunca deben entrar al estado del agente.
"""
from __future__ import annotations

import textwrap
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss

from data import FOLDS, VENTANA_LARGA, calcular_features, retornos_horarios

HORAS_POR_ANO = 24 * 365
FIN_ENTRENAMIENTO = FOLDS[4]["train"][1]
ALFA = 0.05

# Parametros del fechado de ciclos (Bry-Boschan simplificado, Pagan y Sossounov 2003).
VENTANA_GIRO_DIAS = 90  # un pico es el maximo de +-90 dias a su alrededor
AMPLITUD_MINIMA = 0.20  # una fase debe mover el precio al menos 20%
FASE_MINIMA_DIAS = 60  # una fase debe durar al menos 60 dias

# Paleta de referencia (skill dataviz): tinta, tinta secundaria, rejilla y dos series.
TINTA, TINTA_2, REJILLA = "#191919", "#666666", "#e7e7e7"
AZUL, NARANJA = "#257de0", "#f47230"
COLOR_FASE = {"alcista": AZUL, "bajista": NARANJA}
ESTILO = {
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": TINTA_2,
    "axes.titlecolor": TINTA,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": REJILLA,
    "grid.linewidth": 0.6,
    "xtick.color": TINTA_2,
    "ytick.color": TINTA_2,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
TAMANO_PAGINA = (11, 8.5)


# ---------------------------------------------------------------- ventanas y huecos

def efecto_de_los_huecos(precios: pd.DataFrame) -> pd.DataFrame:
    """Por ano: cuanto se desfasan las ventanas medidas en filas y que cuesta medirlas en horas.

    Describe el archivo completo (como la auditoria) para justificar las ventanas de calendario de
    data.calcular_variables; no ajusta nada. La version por filas se calcula aqui solo para comparar.
    """
    fechas = precios.index.to_series()
    horas_24_filas = (fechas - fechas.shift(24)) / pd.Timedelta(hours=1)
    horas_168_filas = (fechas - fechas.shift(VENTANA_LARGA)) / pd.Timedelta(hours=1)
    retorno_por_filas = np.log(precios["close"] / precios["close"].shift(1))
    vol_168_filas = retorno_por_filas.rolling(VENTANA_LARGA).std()
    features = calcular_features(precios)
    vol_168_calendario = features["vol_168"]
    calentado = precios.index >= precios.index[0] + pd.Timedelta(hours=VENTANA_LARGA)
    sin_observacion = features.isna().any(axis=1) & calentado
    tabla = pd.DataFrame(
        {
            "barras": fechas.groupby(fechas.dt.year).size(),
            "frac_ventana_24_filas_mayor_24h": (horas_24_filas > 24).groupby(fechas.dt.year).mean(),
            "frac_ventana_168_filas_mayor_168h": (horas_168_filas > VENTANA_LARGA).groupby(fechas.dt.year).mean(),
            "vol_168_media_por_filas": vol_168_filas.groupby(fechas.dt.year).mean(),
            "vol_168_media_por_calendario": vol_168_calendario.groupby(fechas.dt.year).mean(),
            "barras_sin_observacion": sin_observacion.groupby(fechas.dt.year).sum(),
        }
    )
    tabla["sesgo_vol_168_por_filas"] = tabla["vol_168_media_por_filas"] / tabla["vol_168_media_por_calendario"] - 1.0
    return tabla.rename_axis("ano").reset_index()


# ---------------------------------------------------------------- regimenes

def cierre_diario(precios: pd.DataFrame) -> pd.Series:
    """Ultimo cierre de cada dia calendario (UTC)."""
    return precios["close"].resample("D").last().dropna()


def _alternar(puntos: list[tuple[pd.Timestamp, str]], diaria: pd.Series) -> list[tuple[pd.Timestamp, str]]:
    """Entre dos picos (o dos valles) consecutivos conserva solo el mas extremo."""
    resultado: list[tuple[pd.Timestamp, str]] = []
    for fecha, tipo in puntos:
        if resultado and resultado[-1][1] == tipo:
            anterior = diaria[resultado[-1][0]]
            if (tipo == "pico" and diaria[fecha] > anterior) or (tipo == "valle" and diaria[fecha] < anterior):
                resultado[-1] = (fecha, tipo)
        else:
            resultado.append((fecha, tipo))
    return resultado


def _primera_fase_invalida(puntos: list, diaria: pd.Series, amplitud: float, fase_minima_dias: int) -> list[int] | None:
    """Indices de los puntos que hay que quitar para eliminar la primera fase corta o de poca amplitud.

    Una fase en un extremo de la muestra solo se valida por duracion (su amplitud esta censurada);
    se elimina quitando su unico punto de giro. Una fase interna se elimina quitando sus dos puntos.
    """
    fechas = [diaria.index[0], *[fecha for fecha, _ in puntos], diaria.index[-1]]
    ultima = len(fechas) - 2
    for j in range(ultima + 1):
        corta = fechas[j + 1] - fechas[j] < pd.Timedelta(days=fase_minima_dias)
        movimiento = abs(np.log(diaria[fechas[j + 1]] / diaria[fechas[j]]))
        debil = 0 < j < ultima and movimiento < np.log(1.0 + amplitud)
        if corta or debil:
            if j == 0:
                return [0]
            if j == ultima:
                return [len(puntos) - 1]
            return [j - 1, j]
    return None


def puntos_de_giro(
    diaria: pd.Series,
    ventana_dias: int = VENTANA_GIRO_DIAS,
    amplitud: float = AMPLITUD_MINIMA,
    fase_minima_dias: int = FASE_MINIMA_DIAS,
) -> list[tuple[pd.Timestamp, str]]:
    """Picos y valles alternados del cierre diario con la regla de ventana, amplitud y duracion."""
    ventana = 2 * ventana_dias + 1
    es_pico = diaria == diaria.rolling(ventana, center=True, min_periods=1).max()
    es_valle = diaria == diaria.rolling(ventana, center=True, min_periods=1).min()
    candidatos = sorted(
        [(fecha, "pico") for fecha in diaria.index[es_pico]] + [(fecha, "valle") for fecha in diaria.index[es_valle]]
    )
    interiores = [c for c in candidatos if diaria.index[0] < c[0] < diaria.index[-1]]
    puntos = _alternar(interiores, diaria)
    while (quitar := _primera_fase_invalida(puntos, diaria, amplitud, fase_minima_dias)) is not None:
        puntos = _alternar([p for i, p in enumerate(puntos) if i not in quitar], diaria)
    return puntos


def sensibilidad_del_fechado(diaria: pd.Series) -> pd.DataFrame:
    """Numero de regimenes y coincidencia con la especificacion base al variar ventana, amplitud y duracion."""
    base = puntos_de_giro(diaria)
    filas = []
    for ventana in (60, 90, 120):
        for amplitud in (0.20, 0.30):
            for fase_minima in (30, 60, 90):
                puntos = puntos_de_giro(diaria, ventana, amplitud, fase_minima)
                filas.append({"ventana_dias": ventana, "amplitud_minima": amplitud, "fase_minima_dias": fase_minima,
                              "regimenes": len(puntos) + 1, "igual_a_la_base": puntos == base})
    return pd.DataFrame(filas)


def fases_de_mercado(diaria: pd.Series, puntos: list[tuple[pd.Timestamp, str]]) -> pd.DataFrame:
    """Tabla de fases (inicio, fin, tipo): despues de un valle la fase es alcista y despues de un pico, bajista."""
    fechas = [diaria.index[0], *[fecha for fecha, _ in puntos], diaria.index[-1]]
    primera = "alcista" if puntos[0][1] == "pico" else "bajista"
    tipos = [primera] + ["alcista" if tipo == "valle" else "bajista" for _, tipo in puntos]
    return pd.DataFrame({"inicio": fechas[:-1], "fin": fechas[1:], "tipo": tipos})


def primer_fold_que_la_entrena(fin: pd.Timestamp) -> int | None:
    """Primer fold cuyo entrenamiento contiene la fase completa (None si ninguno)."""
    for fold, fechas in FOLDS.items():
        if fin <= pd.Timestamp(fechas["train"][1]):
            return fold
    return None


def caracterizar_regimenes(precios: pd.DataFrame, fases: pd.DataFrame) -> pd.DataFrame:
    """Duracion, retorno, tendencia y volatilidad anualizadas y drawdown maximo de cada fase."""
    retornos = retornos_horarios(precios)
    filas = []
    for numero, fase in enumerate(fases.itertuples(), start=1):
        fin_dia = fase.fin + pd.Timedelta(hours=23)
        cierre = precios["close"].loc[fase.inicio : fin_dia]
        anos = (cierre.index[-1] - cierre.index[0]) / pd.Timedelta(days=365)
        log_total = np.log(cierre.iloc[-1] / cierre.iloc[0])
        filas.append(
            {
                "regimen": f"R{numero}",
                "tipo": fase.tipo,
                "inicio": fase.inicio.date(),
                "fin": fase.fin.date(),
                "dias": (fase.fin - fase.inicio).days,
                "retorno_total": np.exp(log_total) - 1.0,
                "tendencia_anual_log": log_total / anos,
                "volatilidad_anual": retornos.loc[fase.inicio : fin_dia].std() * np.sqrt(HORAS_POR_ANO),
                "max_drawdown": (cierre / cierre.cummax() - 1.0).min(),
                "primer_fold_que_la_entrena": primer_fold_que_la_entrena(fase.fin),
            }
        )
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- retornos

def estadisticos_retornos(retornos: pd.Series, nombre: str) -> dict[str, float | str]:
    """Momentos, prueba de Jarque-Bera y frecuencia de colas mas alla de 4 desviaciones contra la normal."""
    x = retornos.dropna()
    z = (x - x.mean()) / x.std()
    jarque_bera = stats.jarque_bera(x)
    return {
        "serie": nombre,
        "observaciones": len(x),
        "media": x.mean(),
        "desviacion": x.std(),
        "asimetria": stats.skew(x),
        "curtosis_exceso": stats.kurtosis(x),
        "jarque_bera": jarque_bera.statistic,
        "p_jarque_bera": jarque_bera.pvalue,
        "frac_mas_4_desv": (z.abs() > 4).mean(),
        "frac_mas_4_desv_normal": 2 * stats.norm.sf(4),
        "minimo": x.min(),
        "maximo": x.max(),
    }


def autocorrelaciones(retornos: pd.Series, rezagos: int) -> pd.DataFrame:
    """ACF de r, |r| y r^2 (los huecos se tratan como faltantes, no se interpolan)."""
    series = {"r": retornos, "abs_r": retornos.abs(), "r2": retornos**2}
    return pd.DataFrame(
        {nombre: acf(serie.to_numpy(), nlags=rezagos, missing="conservative") for nombre, serie in series.items()},
        index=pd.RangeIndex(rezagos + 1, name="rezago"),
    )


def ljung_box(retornos: pd.Series, rezagos: list[int]) -> pd.DataFrame:
    """Prueba de Ljung-Box de no autocorrelacion para r, |r| y r^2 en los rezagos indicados."""
    filas = []
    for nombre, serie in {"r": retornos, "abs_r": retornos.abs(), "r2": retornos**2}.items():
        resultado = acorr_ljungbox(serie.dropna(), lags=rezagos)
        for rezago, fila in resultado.iterrows():
            filas.append({"serie": nombre, "rezago": rezago, "estadistico": fila["lb_stat"], "p_valor": fila["lb_pvalue"]})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- estacionariedad

def adf_y_kpss(serie: pd.Series) -> dict[str, float | str]:
    """ADF (H0: raiz unitaria) y KPSS (H0: estacionaria en nivel) con una conclusion conjunta.

    KPSS reporta p-valores solo dentro de [0.01, 0.10]; fuera de ese rango el valor esta acotado y
    se marca en `kpss_p_acotado`.
    """
    x = serie.dropna().to_numpy()
    adf_estadistico, adf_p, *_ = adfuller(x, autolag="AIC", result_object=False)
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", InterpolationWarning)
        kpss_estadistico, kpss_p, *_ = kpss(x, regression="c", nlags="auto", result_object=False)
    return {
        "adf_estadistico": adf_estadistico,
        "adf_p": adf_p,
        "kpss_estadistico": kpss_estadistico,
        "kpss_p": kpss_p,
        "kpss_p_acotado": any(issubclass(a.category, InterpolationWarning) for a in avisos),
        "conclusion": conclusion_estacionariedad(adf_p, kpss_p),
    }


def conclusion_estacionariedad(adf_p: float, kpss_p: float) -> str:
    """Combina ambas pruebas: estacionaria solo si ADF rechaza y KPSS no rechaza al 5%."""
    adf_rechaza, kpss_rechaza = adf_p < ALFA, kpss_p < ALFA
    if adf_rechaza and not kpss_rechaza:
        return "estacionaria"
    if not adf_rechaza and kpss_rechaza:
        return "no estacionaria"
    return "ambigua"


def estacionariedad_por_fold(precios: pd.DataFrame) -> pd.DataFrame:
    """ADF y KPSS de precio, log-precio y retorno horario en el entrenamiento de cada fold."""
    filas = []
    for fold, fechas in FOLDS.items():
        tramo = precios.loc[fechas["train"][0] : fechas["train"][1]]
        series = {
            "precio": tramo["close"],
            "log_precio": np.log(tramo["close"]),
            "retorno_horario": retornos_horarios(tramo),
        }
        for nombre, serie in series.items():
            filas.append({"fold": fold, "serie": nombre, "observaciones": serie.count(), **adf_y_kpss(serie)})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- figuras

def _sombrear_regimenes(eje: plt.Axes, fases: pd.DataFrame) -> None:
    """Sombrea cada fase con el color de su tipo."""
    for fase in fases.itertuples():
        eje.axvspan(fase.inicio, fase.fin, color=COLOR_FASE[fase.tipo], alpha=0.12, linewidth=0)


def _marcar_fines_de_entrenamiento(eje: plt.Axes) -> None:
    """Linea vertical en el fin del entrenamiento de los folds 1 a 3 (el del fold 4 es el borde)."""
    for fold in (1, 2, 3):
        fin = pd.Timestamp(FOLDS[fold]["train"][1])
        eje.axvline(fin, color=TINTA_2, linestyle="--", linewidth=0.8)
        eje.annotate(f"fin train\nfold {fold}", (fin, 1.0), xycoords=("data", "axes fraction"),
                     ha="right", va="top", fontsize=8, color=TINTA_2, xytext=(-3, -3), textcoords="offset points")


def _texto_celda(valor: object) -> str:
    """Formato de una celda: flotantes con 4 cifras significativas y enteros con separador de miles."""
    if isinstance(valor, (bool, np.bool_)):
        return "si" if valor else "no"
    if isinstance(valor, (int, np.integer)):
        return f"{valor:,}"
    if isinstance(valor, (float, np.floating)):
        return f"{valor:.4g}"
    return str(valor)


def figura_tabla(titulo: str, tabla: pd.DataFrame, nota: str) -> plt.Figure:
    """Pagina con una tabla (encabezados partidos en renglones) y una nota al pie."""
    figura, eje = plt.subplots(figsize=TAMANO_PAGINA)
    eje.axis("off")
    eje.set_title(titulo, loc="left", pad=12)
    encabezados = [textwrap.fill(str(columna).replace("_", " "), 10, break_long_words=False) for columna in tabla.columns]
    texto = [[_texto_celda(valor) for valor in fila] for fila in tabla.itertuples(index=False)]
    celdas = eje.table(cellText=texto, colLabels=encabezados, loc="upper center", cellLoc="center")
    celdas.auto_set_font_size(False)
    celdas.set_fontsize(8.5)
    celdas.scale(1.0, 1.4)
    for (fila, _), celda in celdas.get_celld().items():
        celda.set_edgecolor(REJILLA)
        if fila == 0:
            celda.set_text_props(color=TINTA, weight="bold")
            celda.set_height(celda.get_height() * 2.2)
    figura.text(0.05, 0.04, nota, fontsize=8.5, color=TINTA_2, wrap=True, va="bottom")
    return figura


def figura_auditoria(auditoria: dict, precios_completos: pd.DataFrame) -> plt.Figure:
    """Resumen de la limpieza del CSV y horas faltantes por ano."""
    figura, (texto, barras) = plt.subplots(1, 2, figsize=TAMANO_PAGINA, gridspec_kw={"width_ratios": [1.1, 1]})
    figura.suptitle("Calidad del archivo de Canvas y limpieza de cargar_precios()", x=0.05, ha="left",
                    fontsize=14, color=TINTA)
    texto.axis("off")
    lineas = [
        f"Filas en el CSV: {auditoria['filas_crudas']:,}",
        f"Marcas Unix en microsegundos: {auditoria['marcas_en_microsegundos']:,} (se pasan a ms)",
        f"Marcas fuera de la hora (hh:28): {auditoria['marcas_fuera_de_la_hora']:,} (piso a la hora)",
        f"Filas con fecha repetida: {auditoria['filas_repetidas_excedentes']:,}",
        f"  de ellas con valores distintos: {auditoria['fechas_repetidas_con_valores_distintos']:,}",
        f"Barras unicas tras limpiar: {auditoria['barras_unicas']:,}",
        f"Horas del calendario: {auditoria['horas_en_calendario']:,}",
        f"Horas faltantes: {auditoria['horas_faltantes']:,} en {auditoria['huecos']:,} huecos",
        f"  faltantes a las 00:00 UTC: {auditoria['faltantes_a_las_00h']:,}",
        "  por ano: " + ", ".join(f"{a}: {n}" for a, n in auditoria["faltantes_a_las_00h_por_ano"].items()),
        f"Hueco mas largo: {auditoria['hueco_mas_largo_horas']} h desde "
        f"{auditoria['primera_hora_del_hueco_mas_largo']:%Y-%m-%d %H:%M}",
        f"Barras con volumen cero: {auditoria['barras_volumen_cero']:,}",
        f"Barras con OHLC incoherente: {auditoria['barras_ohlc_incoherentes']:,}",
        "|apertura(t) / cierre(t-1) - 1|, barras seguidas:",
        f"  mediana {auditoria['salto_apertura_vs_cierre_previo_mediana']:.1e}, "
        f"p99 {auditoria['salto_apertura_vs_cierre_previo_p99']:.2%}",
        "",
        "No se rellenan horas: rellenar inventaria precios",
        "a los que el entorno podria operar. Las variables",
        "usan ventanas en horas de calendario.",
    ]
    texto.text(0.0, 0.95, "\n".join(lineas), va="top", family="monospace", fontsize=9.5, color=TINTA)
    por_ano = pd.Series(auditoria["horas_faltantes_por_ano"])
    anos = range(precios_completos.index[0].year, precios_completos.index[-1].year + 1)
    por_ano = por_ano.reindex(anos, fill_value=0)
    barras.bar([str(a) for a in por_ano.index], por_ano.to_numpy(), color=AZUL, width=0.7, label="horas faltantes")
    for x, valor in enumerate(por_ano.to_numpy()):
        barras.annotate(f"{valor}", (x, valor), ha="center", va="bottom", fontsize=8, color=TINTA_2,
                        xytext=(0, 2), textcoords="offset points")
    barras.set_title("Horas faltantes por ano (archivo completo)")
    barras.set_xlabel("Ano")
    barras.set_ylabel("Horas faltantes")
    barras.legend(loc="upper left")
    figura.tight_layout(rect=(0, 0, 1, 0.94))
    return figura


def figura_regimenes(precios: pd.DataFrame, fases: pd.DataFrame) -> plt.Figure:
    """Precio en escala logaritmica y drawdown desde el maximo historico, con los regimenes sombreados."""
    figura, (eje_precio, eje_dd) = plt.subplots(2, 1, figsize=TAMANO_PAGINA, sharex=True,
                                                gridspec_kw={"height_ratios": [2, 1]})
    cierre = precios["close"]
    for eje in (eje_precio, eje_dd):
        _sombrear_regimenes(eje, fases)
    eje_precio.plot(cierre.index, cierre, color=TINTA, linewidth=0.8, label="cierre horario")
    eje_precio.set_yscale("log")
    eje_precio.set_ylabel("Precio (USDT, escala log)")
    eje_precio.set_title("BTCUSDT 2017-08 a 2024-12: regimenes por fechado de ciclos (ventana 90 d, amplitud 20%, fase 60 d)")
    for numero, fase in enumerate(fases.itertuples(), start=1):
        medio = fase.inicio + (fase.fin - fase.inicio) / 2
        eje_precio.annotate(f"R{numero}", (medio, 0.02), xycoords=("data", "axes fraction"), ha="center",
                            fontsize=8, color=TINTA)
    _marcar_fines_de_entrenamiento(eje_precio)
    leyenda = [Patch(color=AZUL, alpha=0.3, label="fase alcista"), Patch(color=NARANJA, alpha=0.3, label="fase bajista"),
               plt.Line2D([], [], color=TINTA, linewidth=0.8, label="cierre horario")]
    eje_precio.legend(handles=leyenda, loc="upper left")
    drawdown = cierre / cierre.cummax() - 1.0
    eje_dd.fill_between(drawdown.index, drawdown, 0, color=TINTA_2, alpha=0.5, linewidth=0, label="drawdown")
    eje_dd.set_ylabel("Drawdown desde maximo")
    eje_dd.set_xlabel("Fecha (UTC)")
    eje_dd.yaxis.set_major_formatter(PercentFormatter(1.0))
    eje_dd.legend(loc="lower left")
    figura.tight_layout()
    return figura


def figura_distribucion(retornos: pd.Series) -> plt.Figure:
    """Densidad empirica del retorno horario estandarizado contra la normal y grafica QQ."""
    z = retornos.dropna()
    z = (z - z.mean()) / z.std()
    figura, (densidad, qq) = plt.subplots(1, 2, figsize=TAMANO_PAGINA)
    figura.suptitle("Retornos horarios: colas mucho mas gruesas que la normal", x=0.05, ha="left", fontsize=14, color=TINTA)
    bordes = np.linspace(-12, 12, 241)
    densidad.hist(z, bins=bordes, density=True, color=AZUL, alpha=0.8, label="retorno horario estandarizado")
    malla = np.linspace(-12, 12, 500)
    densidad.plot(malla, stats.norm.pdf(malla), color=NARANJA, linewidth=2, label="normal estandar")
    densidad.set_yscale("log")
    densidad.set_ylim(1e-6, 1)
    densidad.set_title("Densidad (escala log)")
    densidad.set_xlabel("Retorno estandarizado (desviaciones)")
    densidad.set_ylabel("Densidad")
    densidad.legend(loc="upper left")
    teoricos = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    qq.scatter(teoricos, np.sort(z.to_numpy()), s=4, color=AZUL, label="cuantiles observados", rasterized=True)
    qq.plot([-5, 5], [-5, 5], color=NARANJA, linewidth=2, label="recta normal")
    qq.set_title("Grafica QQ contra la normal")
    qq.set_xlabel("Cuantil teorico normal")
    qq.set_ylabel("Cuantil observado")
    qq.legend(loc="upper left")
    figura.tight_layout(rect=(0, 0, 1, 0.94))
    return figura


def figura_autocorrelacion(tabla_acf: pd.DataFrame, observaciones: int) -> plt.Figure:
    """ACF de r, |r| y r^2 con la banda de 95% bajo ruido blanco."""
    banda = 1.96 / np.sqrt(observaciones)
    titulos = {"r": "Retorno r", "abs_r": "Retorno absoluto |r|", "r2": "Retorno al cuadrado r^2"}
    figura, ejes = plt.subplots(3, 1, figsize=TAMANO_PAGINA, sharex=True)
    figura.suptitle("Autocorrelacion de retornos horarios (train 2017-08 a 2024-12)", x=0.05, ha="left",
                    fontsize=14, color=TINTA)
    rezagos = tabla_acf.index[1:]
    for eje, (columna, titulo) in zip(ejes, titulos.items()):
        eje.bar(rezagos, tabla_acf[columna].iloc[1:], color=AZUL, width=0.8, label="ACF")
        eje.axhspan(-banda, banda, color=NARANJA, alpha=0.2, linewidth=0, label="banda 95% ruido blanco")
        eje.set_xticks(range(0, rezagos[-1] + 1, 24))
        eje.set_title(titulo, fontsize=11)
        eje.set_ylabel("ACF")
        eje.legend(loc="upper right", fontsize=8)
    ejes[-1].set_xlabel("Rezago (horas; marcas cada 24 h)")
    figura.tight_layout(rect=(0, 0, 1, 0.95))
    return figura


def figura_volatilidad(precios: pd.DataFrame, fases: pd.DataFrame) -> plt.Figure:
    """Volatilidad movil de 30 dias (agrupamiento) y retorno absoluto medio por hora UTC."""
    retornos = retornos_horarios(precios)
    movil = retornos.rolling("720h", min_periods=360).std() * np.sqrt(HORAS_POR_ANO)
    por_hora = retornos.abs().groupby(retornos.index.hour).mean()
    figura, (eje_vol, eje_hora) = plt.subplots(2, 1, figsize=TAMANO_PAGINA)
    _sombrear_regimenes(eje_vol, fases)
    eje_vol.plot(movil.index, movil, color=TINTA, linewidth=1, label="volatilidad 30 d anualizada")
    eje_vol.yaxis.set_major_formatter(PercentFormatter(1.0))
    eje_vol.set_title("Volatilidad movil de 30 dias con regimenes sombreados")
    eje_vol.set_xlabel("Fecha (UTC)")
    eje_vol.set_ylabel("Volatilidad anualizada")
    eje_vol.legend(handles=[eje_vol.lines[0], Patch(color=AZUL, alpha=0.3, label="fase alcista"),
                            Patch(color=NARANJA, alpha=0.3, label="fase bajista")], loc="upper right")
    eje_hora.bar(por_hora.index, por_hora.to_numpy(), color=AZUL, width=0.7, label="|r| medio")
    eje_hora.set_title("Estacionalidad intradia: retorno absoluto medio por hora")
    eje_hora.set_xlabel("Hora de apertura de la barra (UTC)")
    eje_hora.set_ylabel("|r| medio")
    eje_hora.set_xticks(range(24))
    eje_hora.legend(loc="upper left")
    figura.tight_layout()
    return figura


# ---------------------------------------------------------------- orquestacion

def _porcentaje(serie: pd.Series) -> pd.Series:
    """Fracciones como texto en porcentaje con un decimal."""
    return serie.map(lambda x: f"{x:.1%}")


def _regimenes_para_pdf(tabla: pd.DataFrame) -> pd.DataFrame:
    """Tabla de regimenes con retornos, volatilidad y drawdown en porcentaje."""
    salida = tabla.copy()
    for columna in ("retorno_total", "volatilidad_anual", "max_drawdown"):
        salida[columna] = _porcentaje(salida[columna])
    salida["tendencia_anual_log"] = salida["tendencia_anual_log"].map(lambda x: f"{x:.2f}")
    return salida


def _retornos_para_pdf(tabla: pd.DataFrame) -> pd.DataFrame:
    """Estadisticos de retornos con una columna por serie."""
    transpuesta = tabla.set_index("serie").T.astype(object)
    transpuesta.loc["observaciones"] = transpuesta.loc["observaciones"].map(lambda x: f"{int(x):,}")
    return transpuesta.rename_axis("estadistico").reset_index()


def texto_p_kpss(p: float, acotado: bool) -> str:
    """p-valor de KPSS como texto: '<0.01' o '>0.10' cuando statsmodels lo acota a su tabla."""
    if acotado:
        return "<0.01" if p <= 0.01 else ">0.10"
    return f"{p:.3f}"


def _estacionariedad_para_pdf(tabla: pd.DataFrame) -> pd.DataFrame:
    """Tabla de ADF y KPSS con el p-valor acotado de KPSS escrito como desigualdad."""
    salida = tabla.drop(columns="kpss_p_acotado").copy()
    salida["kpss_p"] = [texto_p_kpss(p, a) for p, a in zip(tabla["kpss_p"], tabla["kpss_p_acotado"])]
    salida["adf_p"] = tabla["adf_p"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    return salida


def generar_eda(precios: pd.DataFrame, auditoria: dict, carpeta: Path) -> dict[str, pd.DataFrame]:
    """Escribe btcusdt_eda.pdf y las tablas eda_*.csv en `carpeta`; regresa las tablas."""
    train = precios.loc[:FIN_ENTRENAMIENTO]
    diaria = cierre_diario(train)
    fases = fases_de_mercado(diaria, puntos_de_giro(diaria))
    retornos = retornos_horarios(train)
    diarios = np.log(diaria / diaria.shift(1))
    tablas = {
        "regimenes": caracterizar_regimenes(train, fases),
        "sensibilidad_regimenes": sensibilidad_del_fechado(diaria),
        "retornos": pd.DataFrame([estadisticos_retornos(retornos, "horario"), estadisticos_retornos(diarios, "diario")]),
        "ljung_box": ljung_box(retornos, [24, 168]),
        "estacionariedad": estacionariedad_por_fold(precios),
        "acf": autocorrelaciones(retornos, 168),
        "ventanas": efecto_de_los_huecos(precios),
    }
    for nombre, tabla in tablas.items():
        tabla.to_csv(carpeta / f"eda_{nombre}.csv", index=nombre == "acf")

    with plt.rc_context(ESTILO), PdfPages(carpeta / "btcusdt_eda.pdf") as pdf:
        # (figura, nombre del PNG suelto para el reporte o None si solo va en el PDF), en orden de pagina.
        paginas = [
            (figura_auditoria(auditoria, precios), "eda_auditoria"),
            (figura_tabla("Efecto de los huecos por ano: ventanas por filas contra ventanas de calendario",
                          tablas["ventanas"],
                          "frac_ventana: fraccion de ventanas de 24 o 168 filas que abarcan mas horas que filas. "
                          "sesgo_vol_168_por_filas: media de vol_168 por filas entre media por calendario, menos 1. "
                          "barras_sin_observacion: barras posteriores a un hueco largo sin datos suficientes para "
                          "las variables del estado (se descartan)."), None),
            (figura_regimenes(train, fases), "eda_regimenes"),
            (figura_tabla("Caracterizacion de regimenes (train 2017-08 a 2024-12)",
                          _regimenes_para_pdf(tablas["regimenes"]),
                          "Retorno y drawdown sobre cierres horarios dentro de la fase; volatilidad = desviacion del "
                          "retorno horario por raiz de 8,760. Los regimenes son descriptivos: el fechado usa una "
                          "ventana centrada y no es causal."), None),
            (figura_tabla("Sensibilidad del fechado de regimenes a sus tres parametros",
                          tablas["sensibilidad_regimenes"],
                          "Base: ventana 90 dias, amplitud 20%, fase minima 60 dias. igual_a_la_base indica si los "
                          "puntos de giro son exactamente los mismos."), None),
            (figura_distribucion(retornos), "eda_distribucion"),
            (figura_tabla("Estadisticos de retornos logaritmicos (train)", _retornos_para_pdf(tablas["retornos"]),
                          "Curtosis en exceso (normal = 0). frac_mas_4_desv compara la frecuencia observada de "
                          "retornos a mas de 4 desviaciones con la que tendria una normal. Un p-valor de 0 es un "
                          "subdesbordamiento numerico (p < 1e-300)."), None),
            (figura_autocorrelacion(tablas["acf"], retornos.count()), "eda_autocorrelacion"),
            (figura_tabla("Ljung-Box (H0: sin autocorrelacion hasta el rezago)", tablas["ljung_box"],
                          "r = retorno horario, abs_r = |r|, r2 = r^2. Un p-valor de 0 es un subdesbordamiento "
                          "numerico."), None),
            (figura_tabla("Estacionariedad por fold de entrenamiento: ADF (H0 raiz unitaria) y KPSS (H0 estacionaria)",
                          _estacionariedad_para_pdf(tablas["estacionariedad"]),
                          "Conclusion al 5%: estacionaria si ADF rechaza y KPSS no; no estacionaria si al reves; "
                          "ambigua en otro caso. KPSS solo tabula p-valores entre 0.01 y 0.10."), None),
            (figura_volatilidad(train, fases), "eda_volatilidad"),
        ]
        for figura, nombre_png in paginas:
            pdf.savefig(figura)
            if nombre_png is not None:
                figura.savefig(carpeta / f"{nombre_png}.png", dpi=150)
            plt.close(figura)
    return tablas
