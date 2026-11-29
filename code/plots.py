"""Figuras del laboratorio. Todas llevan titulo, ejes etiquetados y leyenda (rubrica G)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def graficar_capital(curvas: dict[str, pd.Series], titulo: str, ruta: Path) -> None:
    """Guarda en `ruta` las curvas de capital, cada una normalizada a 1 en su inicio."""
    figura, eje = plt.subplots(figsize=(10, 5))
    for nombre, curva in curvas.items():
        eje.plot(curva.index, curva / curva.iloc[0], label=nombre)
    eje.set_title(titulo)
    eje.set_xlabel("Fecha")
    eje.set_ylabel("Capital (inicio = 1)")
    eje.legend()
    eje.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)


def graficar_entrenamiento(monitores: dict[str, Path], titulo: str, ruta: Path, ventana: int = 20,
                           anotaciones: dict[float, str] | None = None) -> None:
    """Guarda la recompensa por episodio (media movil) contra los pasos acumulados, una linea por corrida.

    `monitores` asocia el nombre de la corrida con su archivo `.monitor.csv` de SB3. `anotaciones`
    marca con una linea vertical los pasos donde cambia el entrenamiento (por ejemplo, el fin de la
    exploracion de DQN).
    """
    figura, eje = plt.subplots(figsize=(10, 5))
    for nombre, archivo in monitores.items():
        episodios = pd.read_csv(archivo, skiprows=1)
        if episodios.empty:
            continue
        pasos = episodios["l"].cumsum()
        suavizada = episodios["r"].rolling(ventana, min_periods=1).mean()
        estilo = "--" if nombre.startswith("PPO") else "-"
        eje.plot(pasos, suavizada, estilo, label=nombre)
    for i, (paso, texto) in enumerate(sorted((anotaciones or {}).items())):
        eje.axvline(paso, color="gray", linestyle=":", linewidth=1.0)
        eje.annotate(texto, xy=(paso, 0.0), xycoords=("data", "axes fraction"), xytext=(4, 8 + 14 * i),
                     textcoords="offset points", fontsize=9, color="dimgray")
    eje.axhline(0.0, color="black", linewidth=0.8)
    eje.set_title(titulo)
    eje.set_xlabel("Pasos de entrenamiento (decisiones)")
    eje.set_ylabel(f"Recompensa por episodio (media movil de {ventana})")
    eje.legend()
    eje.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)
