"""Contabilidad de una operacion y funciones de contribucion (3.4).

Los costos de 0.125% por lado forman parte de la contribucion: se cobran sobre el nocional
de entrada y sobre el nocional de salida.
"""
from __future__ import annotations

import math
from typing import Callable

COSTO_POR_LADO = 0.00125


def pnl_operacion(
    lado: int, precio_entrada: float, precio_salida: float, nocional: float, costo: float = COSTO_POR_LADO
) -> tuple[float, float, float]:
    """Regresa (P&L bruto, costos, P&L neto) en dolares de una operacion larga (+1) o corta (-1)."""
    unidades = nocional / precio_entrada
    bruto = lado * unidades * (precio_salida - precio_entrada)
    costos = costo * unidades * (precio_entrada + precio_salida)
    return bruto, costos, bruto - costos


def crecimiento_log(capital_antes: float, capital_despues: float) -> float:
    """Contribucion terminal: log del crecimiento del capital entre la apertura y el cierre."""
    return math.log(capital_despues / capital_antes)


def retorno_simple(capital_antes: float, capital_despues: float) -> float:
    """Contribucion terminal alternativa: retorno neto simple de la operacion."""
    return capital_despues / capital_antes - 1.0


CONTRIBUCIONES: dict[str, Callable[[float, float], float]] = {
    "crecimiento_log": crecimiento_log,
    "retorno_simple": retorno_simple,
}
