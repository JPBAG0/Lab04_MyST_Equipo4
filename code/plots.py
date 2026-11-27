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
