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
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "code"))

import pandas as pd  # noqa: E402
from stable_baselines3.common.env_checker import check_env  # noqa: E402

from analisis_prueba import analizar_prueba  # noqa: E402
from analisis_variables import generar_analisis_variables  # noqa: E402
from data import FOLDS, SEED, DatosFold, auditar_datos, cargar_precios, cargar_sp500, leer_csv_crudo, preparar_fold  # noqa: E402
from eda import generar_eda  # noqa: E402
from env import ParametrosEnv, TradingEnv  # noqa: E402
from evaluate import (  # noqa: E402
    Politica,
    bitacora_comprar_y_mantener,
    curva_horaria,
    evaluar,
    exceso_sobre,
    indexar,
    metricas,
    politica_aleatoria,
    relacion_con_btc,
    siempre_largo,
    siempre_plano,
)
from plots import graficar_capital, graficar_entrenamiento  # noqa: E402
from train import entrenar, politica_de  # noqa: E402

ARTEFACTOS = RAIZ / "artifacts"
MODELOS = ARTEFACTOS / "modelos"
SEMILLAS = [SEED, SEED + 1, SEED + 2]
# DQN es el algoritmo principal (con el que se eligio el diseno en validacion); PPO es el segundo, como comparacion.
ALGORITMOS = ["DQN", "PPO"]
PASOS = 50_000  # los mismos de los experimentos de diseno (code/experimentos.py)
COLUMNAS_RESUMEN = ["fold", "politica", "retorno_total", "sharpe", "max_drawdown", "operaciones"]


def anotaciones_entrenamiento(pasos: int) -> dict[float, str]:
    """Pasos donde cambia el entrenamiento con los hiperparametros por omision de SB3."""
    return {
        0.1 * pasos: "DQN: termina la exploración (ε llega a 0.05 al 10% de los pasos)",
        2_048: "PPO: primera actualización (2,048 pasos)",
    }


def busqueda_en_validacion(fold: int) -> pd.DataFrame:
    """Filas del fold en la busqueda de diseno de code/experimentos.py (variantes x semillas, en validacion).

    Se agregan a validation_results_fold_k.csv para que ese archivo contenga toda la busqueda que
    decidio la configuracion congelada. Si los experimentos no se han corrido, regresa una tabla vacia.
    """
    ruta = ARTEFACTOS / "variantes_validacion.csv"
    if not ruta.exists():
        return pd.DataFrame()
    tabla = pd.read_csv(ruta)
    tabla = tabla[tabla["fold"] == fold]
    return tabla.assign(origen="busqueda_de_diseno", tramo="val",
                        politica="DQN_" + tabla["variante"] + "_semilla" + tabla["semilla"].astype(str))


def lineas_base() -> dict[str, Politica]:
    """Politicas de referencia; el aleatorio se crea de nuevo en cada tramo para que sea reproducible."""
    return {"siempre_plano": siempre_plano, "siempre_largo": siempre_largo, "aleatorio": politica_aleatoria(SEED)}


def evaluar_tramo(
    datos: DatosFold, tramo: str, politicas: dict[str, Politica], parametros: ParametrosEnv
) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, pd.DataFrame]]:
    """Evalua cada politica en un tramo del fold; regresa (metricas, curvas de capital, bitacoras).

    Sin corte por ruina (fraccion_ruina = 0) para recorrer el tramo completo; en entrenamiento sigue en 0.5.
    """
    parte = datos.tramos[tramo]
    sin_ruina = replace(parametros, fraccion_ruina=0.0)
    bitacora_ref = bitacora_comprar_y_mantener(parte.precios, parametros.capital_inicial)
    referencia = curva_horaria(bitacora_ref, parte.precios, parametros.capital_inicial).rename("comprar_y_mantener")
    de_referencia = metricas(referencia, bitacora_ref)
    bitacora_sp500, sp500 = indexar(cargar_sp500(), parte.precios, parametros.capital_inicial)
    de_sp500 = metricas(sp500, bitacora_sp500)
    curvas = {"comprar_y_mantener": referencia, "indexar_sp500": sp500}
    bitacoras = {"comprar_y_mantener": bitacora_ref, "indexar_sp500": bitacora_sp500}
    resultados = {"comprar_y_mantener": de_referencia, "indexar_sp500": de_sp500}
    for nombre, politica in politicas.items():
        env = TradingEnv(parte.precios, parte.observaciones.to_numpy(), sin_ruina)
        resultados[nombre], bitacoras[nombre], curvas[nombre] = evaluar(env, politica, parte.precios, SEED)
    filas = [
        {"fold": datos.fold, "tramo": tramo, "politica": nombre, **resultado,
         **relacion_con_btc(curvas[nombre], parte.precios),
         **exceso_sobre(resultado, de_referencia, "comprar_y_mantener"),
         **exceso_sobre(resultado, de_sp500, "sp500")}
        for nombre, resultado in resultados.items()
    ]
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
    for algoritmo in ALGORITMOS:
        for semilla in semillas:
            nombre = f"{algoritmo}_semilla{semilla}"
            agentes[nombre] = politica_de(entrenar(datos, semilla, algoritmo, pasos, parametros, MODELOS))
            monitores[nombre] = MODELOS / f"{algoritmo}_fold{fold}_semilla{semilla}.monitor.csv"
    graficar_entrenamiento(monitores, f"Fold {fold}: entrenamiento (DQN línea continua, PPO punteada)",
                           ARTEFACTOS / f"training_curves_fold_{fold}.png", anotaciones=anotaciones_entrenamiento(pasos))

    validacion, curvas, _ = evaluar_tramo(datos, "val", {**lineas_base(), **agentes}, parametros)
    pd.concat([validacion.assign(origen="corrida_final"), busqueda_en_validacion(fold)], ignore_index=True).to_csv(
        ARTEFACTOS / f"validation_results_fold_{fold}.csv", index=False)
    graficar_capital(curvas, f"Fold {fold}: capital en validación", ARTEFACTOS / f"capital_validacion_fold_{fold}.png")
    print(validacion[COLUMNAS_RESUMEN].to_string(index=False))
    if not con_prueba:
        return None

    # El agente que va a prueba se elige solo con validacion: la semilla de DQN de mayor retorno total.
    de_agentes = validacion[validacion["politica"].str.startswith(f"{ALGORITMOS[0]}_")]
    elegido = de_agentes.loc[de_agentes["retorno_total"].idxmax(), "politica"]
    prueba, curvas, bitacoras = evaluar_tramo(datos, "test", {**lineas_base(), **agentes}, parametros)
    prueba["elegido_en_validacion"] = prueba["politica"] == elegido
    bitacoras[elegido].to_csv(ARTEFACTOS / f"trade_log_fold_{fold}.csv", index=False)
    contra_benchmarks = {f"agente ({elegido})": curvas[elegido], "comprar y mantener BTC": curvas["comprar_y_mantener"],
                         "indexar S&P 500": curvas["indexar_sp500"], "siempre plano (efectivo)": curvas["siempre_plano"]}
    graficar_capital(contra_benchmarks, f"Fold {fold}: capital en prueba",
                     ARTEFACTOS / f"equity_curves_test_fold_{fold}.png")
    return prueba


def agregar_entre_folds(resumen: pd.DataFrame) -> pd.DataFrame:
    """Agrega a las filas por fold la media y la desviacion estandar entre folds de cada politica (3.6).

    El agente elegido en validacion puede ser una semilla distinta en cada fold; por eso tambien se
    agrega como la politica `agente_elegido`.
    """
    elegido = resumen[resumen["elegido_en_validacion"]].assign(politica="agente_elegido")
    por_fold = pd.concat([resumen, elegido], ignore_index=True)
    numericas = por_fold.select_dtypes("number").columns.drop("fold")
    grupos = por_fold.groupby("politica", sort=False)[numericas]
    media = grupos.mean().reset_index().assign(fold="media", tramo="test")
    desviacion = grupos.std().reset_index().assign(fold="desv_est", tramo="test")
    return pd.concat([por_fold, media, desviacion], ignore_index=True)


def main() -> None:
    """Ejecuta el pipeline con semillas fijas y escribe los artefactos en artifacts/."""
    argumentos = argparse.ArgumentParser(description="Lab 04: agente de RL para BTCUSDT")
    argumentos.add_argument("--rapido", action="store_true", help="un fold, una semilla y pocos pasos")
    argumentos.add_argument("--prueba", action="store_true", help="evalua tambien el conjunto de prueba (una sola vez)")
    opciones = argumentos.parse_args()

    MODELOS.mkdir(parents=True, exist_ok=True)
    precios = cargar_precios()
    if not opciones.rapido:
        generar_eda(precios, auditar_datos(leer_csv_crudo()), ARTEFACTOS)
        generar_analisis_variables(precios, ARTEFACTOS)
    folds = [1] if opciones.rapido else list(FOLDS)
    semillas = SEMILLAS[:1] if opciones.rapido else SEMILLAS
    pasos = 2_000 if opciones.rapido else PASOS
    parametros = ParametrosEnv()

    de_prueba = [correr_fold(precios, fold, semillas, pasos, parametros, opciones.prueba) for fold in folds]
    if opciones.prueba:
        resumen = pd.concat([tabla for tabla in de_prueba if tabla is not None], ignore_index=True)
        agregar_entre_folds(resumen).to_csv(ARTEFACTOS / "metrics_summary.csv", index=False)
        print(resumen[COLUMNAS_RESUMEN].to_string(index=False))
        elegidos = dict(zip(resumen.loc[resumen["elegido_en_validacion"], "fold"],
                            resumen.loc[resumen["elegido_en_validacion"], "politica"]))
        analizar_prueba(precios, elegidos, replace(parametros, fraccion_ruina=0.0), MODELOS, ARTEFACTOS, SEED)


if __name__ == "__main__":
    main()
