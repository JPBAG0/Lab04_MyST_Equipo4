"""Figuras de la presentacion que no genera main.py; salen de los CSV de artifacts/.

Uso: python docs/figuras_presentacion.py (despues de main.py --prueba y code/experimentos.py).
Escribe en docs/figuras/. Todas llevan titulo, ejes etiquetados y leyenda (rubrica G).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
ARTEFACTOS = RAIZ / "artifacts"
sys.path.insert(0, str(RAIZ / "code"))
from data import cargar_precios, cargar_sp500, preparar_fold  # noqa: E402
from evaluate import comprar_y_mantener, curva_horaria, indexar  # noqa: E402

CAPITAL = 10_000.0
FIGURAS = Path(__file__).resolve().parent / "figuras"
ESTILO = {"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14, "legend.fontsize": 12,
          "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False}
AZUL, NARANJA, GRIS, ROJO, VERDE = "#1F3A5F", "#D9822B", "#8A949C", "#B03A2E", "#2E7D4F"


GRANDE = {"font.size": 18, "axes.titlesize": 19, "axes.labelsize": 18, "legend.fontsize": 18,
          "xtick.labelsize": 16, "ytick.labelsize": 17}  # figuras que ocupan media diapositiva o menos


def guardar(figura: plt.Figure, nombre: str, margen: tuple[float, float, float, float] = (0, 0, 1, 1)) -> None:
    """Guarda la figura en docs/figuras/ y la cierra; `margen` deja espacio para una leyenda de la figura."""
    figura.tight_layout(rect=margen)
    figura.savefig(FIGURAS / f"{nombre}.png", dpi=160)
    plt.close(figura)


def figura_contribucion(resumen: pd.DataFrame) -> None:
    """Retorno en validacion y operaciones al ano contra el peso lambda de la penalizacion por drawdown."""
    variantes = {"base": 0.0, "drawdown_0.5": 0.5, "drawdown_1": 1.0, "drawdown_2": 2.0,
                 "drawdown_4": 4.0, "drawdown_8": 8.0}
    tabla = resumen.loc[list(variantes)].assign(lam=list(variantes.values()))
    posiciones = np.arange(len(tabla))
    figura, eje = plt.subplots(figsize=(11, 5.2))
    colores = [NARANJA if lam == 2.0 else AZUL for lam in tabla["lam"]]
    eje.bar(posiciones, tabla["retorno_total_mean"] * 100, yerr=tabla["retorno_total_std"] * 100, capsize=5,
            color=colores, label="Retorno total en validación (media de 4 folds ± desv.)")
    eje.axhline(0, color="black", linewidth=0.8)
    eje.set_xticks(posiciones, [f"λ = {lam:g}" for lam in tabla["lam"]])
    eje.set_ylabel("Retorno total (%)")
    eje.set_xlabel("Peso de la penalización por drawdown (λ = 0 es la contribución terminal pura)")
    operaciones = eje.twinx()
    operaciones.plot(posiciones, tabla["operaciones_mean"], "o-", color=GRIS, linewidth=2, label="Operaciones al año")
    operaciones.set_ylabel("Operaciones al año")
    operaciones.spines["top"].set_visible(False)
    lineas = [h for e in (eje, operaciones) for h in e.get_legend_handles_labels()[0]]
    etiquetas = [t for e in (eje, operaciones) for t in e.get_legend_handles_labels()[1]]
    eje.legend(lineas, etiquetas, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    eje.set_title("La penalización mejora el resultado porque el agente opera menos (λ = 2 elegido)")
    guardar(figura, "contribucion_lambda")


def figura_ablacion(resumen: pd.DataFrame) -> None:
    """Retorno en validacion del diseno elegido sin cada familia de variables."""
    variantes = {"drawdown_2": "Estado completo", "sin_retorno": "Sin retornos", "sin_volatilidad": "Sin volatilidad",
                 "sin_tendencia": "Sin tendencia", "sin_actividad": "Sin actividad"}
    tabla = resumen.loc[list(variantes)]
    posiciones = np.arange(len(tabla))[::-1]
    etiquetas = [f"{nombre}\n{fila['operaciones_mean']:.0f} operaciones/año"
                 for nombre, (_, fila) in zip(variantes.values(), tabla.iterrows())]
    with plt.rc_context(GRANDE):
        figura, eje = plt.subplots(figsize=(7.2, 6.4))
        colores = [AZUL] + [GRIS] * (len(tabla) - 1)
        eje.barh(posiciones, tabla["retorno_total_mean"] * 100, xerr=tabla["retorno_total_std"] * 100, capsize=6,
                 color=colores, height=0.7)
        eje.set_yticks(posiciones, etiquetas)
        eje.axvline(0, color="black", linewidth=1.0)
        eje.set_xlim(-70, 10)
        eje.set_xlabel("Retorno en validación (%)\nmedia de 4 folds ± desv. entre folds")
        eje.set_title("Ablación por familia de variables\n(DQN, λ = 2, 3 semillas)")
        guardar(figura, "ablacion_familias")


def figura_bruto_y_costos(bruto: pd.DataFrame) -> None:
    """P&L bruto por operacion contra el costo de 0.25% por vuelta completa, en validacion."""
    variantes = {"base": "λ = 0", "drawdown_0.5": "λ = 0.5", "drawdown_1": "λ = 1", "drawdown_2": "λ = 2"}
    tabla = bruto[bruto["variante"].isin(variantes)].groupby("variante")[["bruto_medio", "costo_medio"]].mean()
    tabla = tabla.loc[list(variantes)]
    posiciones = np.arange(len(tabla))
    figura, eje = plt.subplots(figsize=(11, 5.2))
    eje.bar(posiciones - 0.2, tabla["bruto_medio"] * 100, width=0.4, color=VERDE, label="Ganancia bruta por operación")
    eje.bar(posiciones + 0.2, tabla["costo_medio"] * 100, width=0.4, color=ROJO, label="Costo por operación (0.125% por lado)")
    eje.set_xticks(posiciones, list(variantes.values()))
    eje.set_ylim(0, 0.33)
    eje.set_ylabel("% del nocional por operación")
    eje.set_xlabel("Contribución")
    eje.set_title("En validación la ganancia bruta es de 3 a 6 veces menor que el costo")
    eje.legend()
    guardar(figura, "bruto_contra_costos")


def figura_horas_faltantes(precios: pd.DataFrame, ventanas: pd.DataFrame) -> None:
    """Horas faltantes por año y fracción de ventanas de 24 filas que abarcan más de 24 horas."""
    calendario = pd.date_range(precios.index[0], precios.index[-1], freq="h")
    faltantes = calendario.difference(precios.index).year.value_counts().reindex(ventanas["ano"], fill_value=0)
    posiciones = np.arange(len(ventanas))
    figura, eje = plt.subplots(figsize=(11, 5.2))
    eje.bar(posiciones, faltantes.to_numpy(), color=AZUL, label="Horas faltantes en el archivo")
    for x, valor in zip(posiciones, faltantes.to_numpy()):
        eje.text(x, valor + 8, f"{valor:,}", ha="center", fontsize=12)
    eje.set_xticks(posiciones, ventanas["ano"].astype(str))
    eje.set_xlabel("Año")
    eje.set_ylabel("Horas faltantes")
    fraccion = eje.twinx()
    fraccion.plot(posiciones, ventanas["frac_ventana_24_filas_mayor_24h"] * 100, "o-", color=NARANJA, linewidth=2,
                  label="Ventanas de 24 filas que duran más de 24 h (%)")
    fraccion.set_ylabel("Ventanas de 24 filas > 24 h (%)")
    fraccion.set_ylim(0, 105)
    fraccion.spines["top"].set_visible(False)
    lineas = [h for e in (eje, fraccion) for h in e.get_legend_handles_labels()[0]]
    etiquetas = [t for e in (eje, fraccion) for t in e.get_legend_handles_labels()[1]]
    eje.legend(lineas, etiquetas, loc="upper left")
    eje.set_title("Faltan 1,114 horas; 987 caen en 2025 y 2026, los años de prueba de los folds 3 y 4")
    guardar(figura, "horas_faltantes")


def figura_capital_prueba(precios: pd.DataFrame) -> None:
    """Capital del agente elegido contra ambos benchmarks en los 4 folds de prueba, reconstruido de trade_log."""
    periodos = {1: "2023", 2: "2024", 3: "2025", 4: "2026 ene-abr"}
    sp500 = cargar_sp500()
    with plt.rc_context(GRANDE):
        figura, ejes = plt.subplots(2, 2, figsize=(12, 8.6))
        for (fold, periodo), eje in zip(periodos.items(), ejes.flat):
            tramo = preparar_fold(precios, fold).tramos["test"].precios
            bitacora = pd.read_csv(ARTEFACTOS / f"trade_log_fold_{fold}.csv")
            agente = curva_horaria(bitacora, tramo, CAPITAL) / CAPITAL
            referencia = comprar_y_mantener(tramo, CAPITAL) / CAPITAL
            indice = indexar(sp500, tramo, CAPITAL)[1] / CAPITAL
            eje.plot(referencia.index, referencia, color=NARANJA, linewidth=1.8, label="Comprar y mantener BTC")
            eje.plot(indice.index, indice, color=VERDE, linewidth=1.8, label="Indexar S&P 500")
            eje.plot(agente.index, agente, color=AZUL, linewidth=2.4, label="Agente (DQN)")
            eje.axhline(1.0, color=GRIS, linewidth=1.2, linestyle="--", label="Efectivo")
            eje.set_title(f"Fold {fold} · {periodo}: agente {agente.iloc[-1] - 1:+.0%}")
            eje.set_ylabel("Capital (inicio = 1)")
            eje.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
            eje.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b-%y"))
        lineas, etiquetas = ejes.flat[0].get_legend_handles_labels()
        figura.legend(lineas, etiquetas, loc="lower center", ncol=4, frameon=False, fontsize=16)
        guardar(figura, "capital_prueba", margen=(0, 0.06, 1, 1))


def main() -> None:
    """Genera las figuras de la presentacion en docs/figuras/."""
    FIGURAS.mkdir(exist_ok=True)
    resumen = pd.read_csv(ARTEFACTOS / "variantes_resumen.csv", index_col=0)
    with plt.rc_context(ESTILO):
        precios = cargar_precios()
        figura_horas_faltantes(precios, pd.read_csv(ARTEFACTOS / "eda_ventanas.csv"))
        figura_capital_prueba(precios)
        figura_contribucion(resumen)
        figura_ablacion(resumen)
        figura_bruto_y_costos(pd.read_csv(ARTEFACTOS / "variantes_bruto_y_costos.csv"))


if __name__ == "__main__":
    main()
