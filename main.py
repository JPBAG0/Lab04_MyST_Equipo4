"""Punto de entrada unico del pipeline del Lab 04.

Uso:
    python main.py              datos, lineas base, entrenamiento y validacion
    python main.py --rapido     corrida corta para comprobar que todo conecta
    python main.py --prueba     ademas evalua el conjunto de prueba

El conjunto de prueba se toca una sola vez, con los hiperparametros congelados (3.6). Por eso
la evaluacion en prueba no corre por omision: hay que pedirla con --prueba.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "code"))

import pandas as pd  # noqa: E402
from stable_baselines3.common.env_checker import check_env  # noqa: E402

from data import FOLDS, SEED, DatosFold, cargar_precios, preparar_fold  # noqa: E402
from env import ParametrosEnv, TradingEnv  # noqa: E402
from evaluate import (  # noqa: E402
    Politica,
    comprar_y_mantener,
    evaluar,
    metricas,
    politica_aleatoria,
    siempre_largo,
    siempre_plano,
)
from plots import graficar_capital, graficar_entrenamiento  # noqa: E402
from train import entrenar, politica_de  # noqa: E402

ARTEFACTOS = RAIZ / "artifacts"
MODELOS = ARTEFACTOS / "modelos"
SEMILLAS = [SEED, SEED + 1, SEED + 2]
ALGORITMO = "DQN"
PASOS = 50_000  # PROVISIONAL
COLUMNAS_RESUMEN = ["fold", "politica", "retorno_total", "sharpe", "max_drawdown", "operaciones"]


def lineas_base() -> dict[str, Politica]:
    """Politicas de referencia; el aleatorio se crea de nuevo en cada tramo para que sea reproducible."""
    return {"siempre_plano": siempre_plano, "siempre_largo": siempre_largo, "aleatorio": politica_aleatoria(SEED)}


def evaluar_tramo(
    datos: DatosFold, tramo: str, politicas: dict[str, Politica], parametros: ParametrosEnv
) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, pd.DataFrame]]:
    """Evalua cada politica en un tramo del fold; regresa (metricas, curvas de capital, bitacoras)."""
    parte = datos.tramos[tramo]
    referencia = comprar_y_mantener(parte.precios, parametros.capital_inicial)
    filas = [{"fold": datos.fold, "tramo": tramo, "politica": "comprar_y_mantener", **metricas(referencia, pd.DataFrame())}]
    curvas, bitacoras = {"comprar_y_mantener": referencia}, {}
    for nombre, politica in politicas.items():
        env = TradingEnv(parte.precios, parte.observaciones.to_numpy(), parametros)
        resultado, bitacora, curva = evaluar(env, politica, parte.precios, SEED)
        filas.append({"fold": datos.fold, "tramo": tramo, "politica": nombre, **resultado})
        curvas[nombre], bitacoras[nombre] = curva, bitacora
    return pd.DataFrame(filas), curvas, bitacoras


def correr_fold(
    precios: pd.DataFrame, fold: int, semillas: list[int], pasos: int, parametros: ParametrosEnv, con_prueba: bool
) -> pd.DataFrame | None:
    """Corre un fold completo y escribe sus artefactos; regresa las metricas de prueba si se pidieron."""
    datos = preparar_fold(precios, fold)
    val = datos.tramos["val"]
    check_env(TradingEnv(val.precios, val.observaciones.to_numpy(), parametros), warn=True)

    agentes: dict[str, Politica] = {}
    monitores: dict[str, Path] = {}
    for semilla in semillas:
        nombre = f"{ALGORITMO}_semilla{semilla}"
        agentes[nombre] = politica_de(entrenar(datos, semilla, ALGORITMO, pasos, parametros, MODELOS))
        monitores[nombre] = MODELOS / f"{ALGORITMO}_fold{fold}_semilla{semilla}.monitor.csv"
    graficar_entrenamiento(monitores, f"Fold {fold}: entrenamiento", ARTEFACTOS / f"training_curves_fold_{fold}.png")

    validacion, curvas, _ = evaluar_tramo(datos, "val", {**lineas_base(), **agentes}, parametros)
    validacion.to_csv(ARTEFACTOS / f"validation_results_fold_{fold}.csv", index=False)
    graficar_capital(curvas, f"Fold {fold}: capital en validacion", ARTEFACTOS / f"capital_validacion_fold_{fold}.png")
    print(validacion[COLUMNAS_RESUMEN].to_string(index=False))
    if not con_prueba:
        return None

    # El agente que va a prueba se elige solo con validacion: la semilla de mayor retorno total.
    de_agentes = validacion[validacion["politica"].isin(agentes)]
    elegido = de_agentes.loc[de_agentes["retorno_total"].idxmax(), "politica"]
    prueba, curvas, bitacoras = evaluar_tramo(datos, "test", {**lineas_base(), **agentes}, parametros)
    prueba["elegido_en_validacion"] = prueba["politica"] == elegido
    bitacoras[elegido].to_csv(ARTEFACTOS / f"trade_log_fold_{fold}.csv", index=False)
    graficar_capital(curvas, f"Fold {fold}: capital en prueba", ARTEFACTOS / f"equity_curves_test_fold_{fold}.png")
    return prueba


def main() -> None:
    """Ejecuta el pipeline con semillas fijas y escribe los artefactos en artifacts/."""
    argumentos = argparse.ArgumentParser(description="Lab 04: agente de RL para BTCUSDT")
    argumentos.add_argument("--rapido", action="store_true", help="un fold, una semilla y pocos pasos")
    argumentos.add_argument("--prueba", action="store_true", help="evalua tambien el conjunto de prueba (una sola vez)")
    opciones = argumentos.parse_args()

    MODELOS.mkdir(parents=True, exist_ok=True)
    precios = cargar_precios()
    folds = [1] if opciones.rapido else list(FOLDS)
    semillas = SEMILLAS[:1] if opciones.rapido else SEMILLAS
    pasos = 2_000 if opciones.rapido else PASOS
    parametros = ParametrosEnv()

    de_prueba = [correr_fold(precios, fold, semillas, pasos, parametros, opciones.prueba) for fold in folds]
    if opciones.prueba:
        resumen = pd.concat([tabla for tabla in de_prueba if tabla is not None], ignore_index=True)
        resumen.to_csv(ARTEFACTOS / "metrics_summary.csv", index=False)
        print(resumen[COLUMNAS_RESUMEN].to_string(index=False))


if __name__ == "__main__":
    main()
