"""Analisis del conjunto de prueba con los agentes ya congelados (3.3, 3.9 y pregunta 6 de la seccion 4).

No elige ni ajusta nada: vuelve a recorrer la prueba con el agente que cada fold eligio en validacion.
- Sensibilidad al supuesto intrabarra (take-profit primero) y a datos que llegan con una barra de retraso.
- Las tres operaciones con mayor perdida de todos los folds, con el estado en el momento de la decision.
- El periodo de mayor drawdown de cada fold y la figura del peor: precio, operaciones y capital.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import Tramo, calcular_features, preparar_fold
from env import ParametrosEnv, TradingEnv
from evaluate import Politica, evaluar
from train import ALGORITMOS, politica_de


def cargar_agente(carpeta: Path, fold: int, nombre: str) -> Politica:
    """Carga el modelo guardado de `nombre` (por ejemplo DQN_semilla43) para el fold."""
    algoritmo, semilla = nombre.split("_semilla")
    return politica_de(ALGORITMOS[algoritmo].load(carpeta / f"{algoritmo}_fold{fold}_semilla{semilla}"))


def con_retraso(tramo: Tramo, barras: int = 1) -> Tramo:
    """Datos que llegan `barras` tarde: en t el agente ve las variables de t - barras.

    Se descartan las primeras `barras` filas porque no tienen dato atrasado. La ejecucion no cambia:
    se sigue llenando en la apertura de t + 1.
    """
    observaciones = tramo.observaciones.shift(barras).iloc[barras:]
    return Tramo(precios=tramo.precios.iloc[barras:], observaciones=observaciones)


def sensibilidad(tramo: Tramo, politica: Politica, parametros: ParametrosEnv, semilla: int) -> list[dict]:
    """Metricas del agente en la prueba bajo el supuesto base y los dos supuestos alternativos."""
    escenarios = {
        "base_stop_primero": (tramo, parametros),
        "take_profit_primero": (tramo, replace(parametros, stop_primero=False)),
        "retraso_1_barra": (con_retraso(tramo), parametros),
    }
    filas = []
    for escenario, (parte, p) in escenarios.items():
        env = TradingEnv(parte.precios, parte.observaciones.to_numpy(), p)
        resultado, bitacora, _ = evaluar(env, politica, parte.precios, semilla)
        ambiguas = int(bitacora["ambigua"].sum()) if len(bitacora) else 0
        filas.append({"escenario": escenario, **resultado, "operaciones_ambiguas": ambiguas,
                      "pct_ambiguas": ambiguas / len(bitacora) if len(bitacora) else np.nan})
    return filas


def estado_a_la_entrada(bitacora: pd.DataFrame, tramo: Tramo, crudas: pd.DataFrame,
                        parametros: ParametrosEnv) -> pd.DataFrame:
    """Cada operacion con el estado en la decision (barra anterior a la entrada).

    Variables de mercado sin normalizar y en z (como las vio el agente) y el estado fisico: capital,
    drawdown de la cuenta y horas plano desde el ultimo cierre.
    """
    decision = bitacora["indice_entrada"] - 1
    capital_antes = parametros.capital_inicial + bitacora["pnl_neto"].cumsum().shift(fill_value=0.0)
    ultimo_cierre = bitacora["indice_salida"].shift(fill_value=0)
    fechas = tramo.precios.index[decision]
    tabla = bitacora[["fecha_entrada", "precio_entrada", "fecha_salida", "precio_salida", "razon_salida", "lado",
                      "pnl_bruto", "costos", "pnl_neto", "duracion_barras", "ambigua"]].copy()
    tabla.insert(0, "fecha_decision", fechas)
    tabla["rendimiento_operacion"] = bitacora["pnl_neto"] / bitacora["nocional"]
    tabla["capital_antes"] = capital_antes.to_numpy()
    tabla["drawdown_cuenta_antes"] = (capital_antes / capital_antes.cummax() - 1.0).to_numpy()
    tabla["barras_plano_antes"] = (decision - ultimo_cierre).to_numpy()
    crudo = crudas.loc[fechas].reset_index(drop=True)
    z = tramo.observaciones.iloc[decision].reset_index(drop=True).add_prefix("z_")
    return pd.concat([tabla.reset_index(drop=True), crudo, z], axis=1)


def periodo_mayor_drawdown(curva: pd.Series) -> dict:
    """Pico, valle, recuperacion (si la hay) y profundidad del mayor drawdown de la curva."""
    caida = curva / curva.cummax() - 1.0
    valle = caida.idxmin()
    pico = curva.loc[:valle].idxmax()
    recupera = curva.loc[valle:][curva.loc[valle:] >= curva.loc[pico]]
    return {"pico": pico, "valle": valle, "recuperacion": recupera.index[0] if len(recupera) else pd.NaT,
            "max_drawdown": caida.loc[valle], "dias_pico_a_valle": (valle - pico) / pd.Timedelta(days=1)}


def graficar_mayor_drawdown(precios: pd.DataFrame, bitacora: pd.DataFrame, curva: pd.Series, periodo: dict,
                            titulo: str, ruta: Path, margen_dias: int = 3) -> None:
    """Precio, entradas y salidas del agente y su capital alrededor del periodo de mayor drawdown."""
    fin = periodo["recuperacion"] if pd.notna(periodo["recuperacion"]) else periodo["valle"]
    desde, hasta = periodo["pico"] - pd.Timedelta(days=margen_dias), fin + pd.Timedelta(days=margen_dias)
    precio = precios.loc[desde:hasta, "close"]
    ops = bitacora[(bitacora["fecha_entrada"] >= desde) & (bitacora["fecha_entrada"] <= hasta)]
    figura, eje = plt.subplots(figsize=(12, 6))
    eje.plot(precio.index, precio, color="gray", linewidth=1.0, label="Cierre BTCUSDT")
    largos, cortos = ops[ops["lado"] == 1], ops[ops["lado"] == -1]
    eje.scatter(largos["fecha_entrada"], largos["precio_entrada"], marker="^", color="tab:green", s=40, label="Entrada larga")
    eje.scatter(cortos["fecha_entrada"], cortos["precio_entrada"], marker="v", color="tab:red", s=40, label="Entrada corta")
    eje.scatter(ops["fecha_salida"], ops["precio_salida"], marker="x", color="black", s=25, label="Salida")
    eje.axvspan(periodo["pico"], periodo["valle"], color="tab:red", alpha=0.08, label="Pico a valle")
    eje.set_xlabel("Fecha (UTC)", fontsize=12)
    eje.set_ylabel("Precio (USDT)", fontsize=12)
    capital = eje.twinx()
    tramo_curva = curva.loc[desde:hasta]
    capital.plot(tramo_curva.index, tramo_curva, color="tab:blue", linewidth=1.2, label="Capital del agente")
    capital.set_ylabel("Capital del agente (USDT)", fontsize=12)
    lineas = eje.get_legend_handles_labels()
    lineas_capital = capital.get_legend_handles_labels()
    # Leyenda debajo de los ejes: dentro tapaba el precio y las operaciones.
    eje.legend(lineas[0] + lineas_capital[0], lineas[1] + lineas_capital[1], loc="upper center",
               bbox_to_anchor=(0.5, -0.12), ncol=6, fontsize=11, frameon=False)
    eje.set_title(titulo, fontsize=14)
    eje.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)


def analizar_prueba(precios: pd.DataFrame, elegidos: dict[int, str], parametros: ParametrosEnv, modelos: Path,
                    carpeta: Path, semilla: int) -> None:
    """Escribe sensibilidad_prueba.csv, peores_operaciones.csv, mayor_drawdown.csv y mayor_drawdown_test.png."""
    crudas = calcular_features(precios)
    filas_sensibilidad, operaciones, periodos, recorridos = [], [], [], {}
    for fold, nombre in elegidos.items():
        tramo = preparar_fold(precios, fold).tramos["test"]
        politica = cargar_agente(modelos, fold, nombre)
        filas_sensibilidad += [{"fold": fold, "agente": nombre, **fila}
                               for fila in sensibilidad(tramo, politica, parametros, semilla)]
        env = TradingEnv(tramo.precios, tramo.observaciones.to_numpy(), parametros)
        _, bitacora, curva = evaluar(env, politica, tramo.precios, semilla)
        if len(bitacora):
            operaciones.append(estado_a_la_entrada(bitacora, tramo, crudas, parametros).assign(fold=fold, agente=nombre))
        periodos.append({"fold": fold, "agente": nombre, **periodo_mayor_drawdown(curva)})
        recorridos[fold] = (tramo.precios, bitacora, curva)

    tabla = pd.DataFrame(filas_sensibilidad)
    numericas = tabla.select_dtypes("number").columns.drop("fold")
    agregada = tabla.groupby("escenario", sort=False)[numericas].agg(["mean", "std"])
    agregada.columns = [f"{c}_{e}" for c, e in agregada.columns]
    tabla.to_csv(carpeta / "sensibilidad_prueba.csv", index=False)
    agregada.to_csv(carpeta / "sensibilidad_prueba_agregada.csv")

    todas = pd.concat(operaciones, ignore_index=True)
    # Rendimiento sobre el nocional, comparable entre folds aunque el capital cambie. Casi todas las
    # salidas por stop empatan en -2.25%; en empate quedan las primeras en el tiempo (fold 1 primero).
    todas.nsmallest(3, "rendimiento_operacion").to_csv(carpeta / "peores_operaciones.csv", index=False)

    tabla_periodos = pd.DataFrame(periodos)
    tabla_periodos.to_csv(carpeta / "mayor_drawdown.csv", index=False)
    peor = tabla_periodos.loc[tabla_periodos["max_drawdown"].idxmin()]
    precios_fold, bitacora, curva = recorridos[int(peor["fold"])]
    graficar_mayor_drawdown(precios_fold, bitacora, curva, peor.to_dict(),
                            f"Fold {int(peor['fold'])}: mayor drawdown del agente en prueba ({peor['max_drawdown']:.1%})",
                            carpeta / "mayor_drawdown_test.png")
    print(agregada.filter(like="retorno_total").to_string())
