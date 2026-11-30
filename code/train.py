"""Entrenamiento con Stable-Baselines3 por fold y semilla (3.5)."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.monitor import Monitor

from data import DatosFold
from env import ParametrosEnv, TradingEnv
from evaluate import Politica

ALGORITMOS: dict[str, type[BaseAlgorithm]] = {"DQN": DQN, "PPO": PPO}
LARGO_EPISODIO = 24 * 30  # episodios de 30 dias con inicio aleatorio; eleccion y alternativa en docs/secciones/formulacion.md


def versiones() -> dict[str, str]:
    """Versiones que el enunciado pide registrar en los metadatos de cada corrida."""
    return {
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def entrenar(
    datos: DatosFold,
    semilla: int,
    algoritmo: str,
    pasos: int,
    parametros: ParametrosEnv,
    carpeta: Path,
    hiper: dict | None = None,
    largo_episodio: int = LARGO_EPISODIO,
) -> BaseAlgorithm:
    """Entrena un modelo sobre el tramo de entrenamiento del fold y guarda monitor, modelo y metadatos."""
    hiper = hiper or {}
    nombre = f"{algoritmo}_fold{datos.fold}_semilla{semilla}"
    tramo = datos.tramos["train"]
    env = Monitor(
        TradingEnv(tramo.precios, tramo.observaciones.to_numpy(), replace(parametros, largo_episodio=largo_episodio)),
        filename=str(carpeta / nombre),
    )
    modelo = ALGORITMOS[algoritmo]("MlpPolicy", env, seed=semilla, verbose=0, **hiper)
    modelo.learn(total_timesteps=pasos)
    modelo.save(carpeta / nombre)
    metadatos = {
        "fold": datos.fold,
        "semilla": semilla,
        "algoritmo": algoritmo,
        "pasos": pasos,
        "hiperparametros": hiper,
        "parametros_env": asdict(parametros),
        "largo_episodio": largo_episodio,
        "versiones": versiones(),
    }
    (carpeta / f"{nombre}.json").write_text(json.dumps(metadatos, indent=2), encoding="utf-8")
    return modelo


def politica_de(modelo: BaseAlgorithm) -> Politica:
    """Convierte un modelo entrenado en una politica determinista obs -> accion."""
    return lambda obs: int(modelo.predict(obs, deterministic=True)[0])
