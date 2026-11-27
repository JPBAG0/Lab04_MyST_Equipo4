"""Punto de entrada unico del pipeline del Lab 04.

Uso:
    python main.py            corrida completa
    python main.py --rapido   corrida corta para comprobar que todo conecta

Etapas ya conectadas: datos, validacion del entorno, lineas base, entrenamiento y evaluacion
en validacion. El conjunto de prueba NO se evalua todavia: se toca una sola vez, cuando los
hiperparametros esten congelados (3.6).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "code"))

import pandas as pd  # noqa: E402
from stable_baselines3.common.env_checker import check_env  # noqa: E402

from data import FOLDS, SEED, cargar_precios, preparar_fold  # noqa: E402
from env import ParametrosEnv, TradingEnv  # noqa: E402
from evaluate import comprar_y_mantener, evaluar, politica_aleatoria, siempre_largo, siempre_plano  # noqa: E402
from plots import graficar_capital  # noqa: E402
from train import entrenar, politica_de  # noqa: E402

ARTEFACTOS = RAIZ / "artifacts"
MODELOS = ARTEFACTOS / "modelos"
SEMILLAS = [SEED, SEED + 1, SEED + 2]
ALGORITMO = "DQN"
PASOS = 50_000  # PROVISIONAL


def correr_fold(precios: pd.DataFrame, fold: int, semillas: list[int], pasos: int, parametros: ParametrosEnv) -> pd.DataFrame:
    """Valida el entorno, mide las lineas base y entrena por semilla; regresa los resultados de validacion."""
    datos = preparar_fold(precios, fold)
    val = datos.tramos["val"]
    check_env(TradingEnv(val.precios, val.observaciones.to_numpy(), parametros), warn=True)

    politicas = {"siempre_plano": siempre_plano, "siempre_largo": siempre_largo, "aleatorio": politica_aleatoria(SEED)}
    for semilla in semillas:
        modelo = entrenar(datos, semilla, ALGORITMO, pasos, parametros, MODELOS)
        politicas[f"{ALGORITMO}_semilla{semilla}"] = politica_de(modelo)

    filas, curvas = [], {"comprar_y_mantener": comprar_y_mantener(val.precios, parametros.capital_inicial)}
    for nombre, politica in politicas.items():
        env = TradingEnv(val.precios, val.observaciones.to_numpy(), parametros)
        resultado, _, curva = evaluar(env, politica, val.precios, SEED)
        filas.append({"fold": fold, "politica": nombre, **resultado})
        curvas[nombre] = curva
    graficar_capital(curvas, f"Fold {fold}: capital en validacion", ARTEFACTOS / f"capital_validacion_fold_{fold}.png")
    return pd.DataFrame(filas)


def main() -> None:
    """Ejecuta el pipeline con semillas fijas y escribe los artefactos en artifacts/."""
    argumentos = argparse.ArgumentParser(description="Lab 04: agente de RL para BTCUSDT")
    argumentos.add_argument("--rapido", action="store_true", help="un fold, una semilla y pocos pasos")
    opciones = argumentos.parse_args()

    MODELOS.mkdir(parents=True, exist_ok=True)
    precios = cargar_precios()
    folds = [1] if opciones.rapido else list(FOLDS)
    semillas = SEMILLAS[:1] if opciones.rapido else SEMILLAS
    pasos = 2_000 if opciones.rapido else PASOS
    parametros = ParametrosEnv()

    for fold in folds:
        resultados = correr_fold(precios, fold, semillas, pasos, parametros)
        resultados.to_csv(ARTEFACTOS / f"validation_results_fold_{fold}.csv", index=False)
        print(resultados[["fold", "politica", "retorno_total", "sharpe", "max_drawdown", "operaciones"]].to_string(index=False))


if __name__ == "__main__":
    main()
