"""Contabilidad de una operacion y funciones de contribucion (3.4).

Los costos de 0.125% por lado forman parte de la contribucion: se cobran sobre el nocional
de entrada y sobre el nocional de salida.

Todas las contribuciones reciben la misma `Transicion`: el capital antes y despues de la
decision, el peor capital valuado a mercado durante la posicion y el pico historico del capital
antes de abrir. Esperar una barra (plano) deja el capital igual y paga 0 en todas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

COSTO_POR_LADO = 0.00125
LAMBDA_DRAWDOWN = 2.0  # elegido en validacion (artifacts/variantes_resumen.csv); criterio en docs/secciones/contribucion.md


@dataclass(frozen=True)
class Transicion:
    """Lo que una contribucion puede ver de una transicion semi-Markov (apertura -> cierre)."""

    capital_antes: float
    capital_despues: float
    peor_capital: float  # minimo del capital valuado a mercado entre la apertura y el cierre
    pico_antes: float  # maximo historico del capital al momento de abrir


def pnl_operacion(
    lado: int, precio_entrada: float, precio_salida: float, nocional: float, costo: float = COSTO_POR_LADO
) -> tuple[float, float, float]:
    """Regresa (P&L bruto, costos, P&L neto) en dolares de una operacion larga (+1) o corta (-1)."""
    unidades = nocional / precio_entrada
    bruto = lado * unidades * (precio_salida - precio_entrada)
    costos = costo * unidades * (precio_entrada + precio_salida)
    return bruto, costos, bruto - costos


def crecimiento_log(t: Transicion) -> float:
    """Contribucion terminal: log del crecimiento del capital entre la apertura y el cierre.

    Es la suma telescopica de los log-retornos por barra de la posicion, asi que pagarla por paso o
    al cierre da lo mismo sin descuento dentro de la operacion. Ignora la trayectoria: una operacion
    que llego a -1.9% y luego cerro en take-profit vale igual que una que subio en linea recta.
    """
    return math.log(t.capital_despues / t.capital_antes)


def drawdown_agregado(t: Transicion) -> float:
    """Drawdown de la cuenta que la operacion agrega: max(0, DD peor durante la posicion - DD al abrir).

    El drawdown se mide contra el pico historico del capital, no contra el capital de entrada, para
    que una perdida dentro de un drawdown ya existente cuente solo por lo que lo profundiza.
    """
    pico = max(t.pico_antes, t.capital_antes)
    dd_antes = 1.0 - t.capital_antes / pico
    dd_peor = 1.0 - t.peor_capital / pico
    return max(0.0, dd_peor - dd_antes)


def crecimiento_log_con_drawdown(t: Transicion, peso: float = LAMBDA_DRAWDOWN) -> float:
    """Alternativa: crecimiento log menos `peso` por el drawdown que la operacion agrega en su trayectoria.

    Usa informacion por paso (el capital valuado a mercado barra por barra) aunque se pague al cierre.
    """
    return crecimiento_log(t) - peso * drawdown_agregado(t)


def retorno_simple(t: Transicion) -> float:
    """Contribucion terminal alternativa: retorno neto simple de la operacion."""
    return t.capital_despues / t.capital_antes - 1.0


CONTRIBUCIONES: dict[str, Callable[..., float]] = {
    "crecimiento_log": crecimiento_log,
    "crecimiento_log_drawdown": crecimiento_log_con_drawdown,
    "retorno_simple": retorno_simple,
}


def contribucion(nombre: str, t: Transicion, peso_drawdown: float = LAMBDA_DRAWDOWN) -> float:
    """Evalua la contribucion `nombre`; solo la de drawdown usa `peso_drawdown`."""
    if nombre == "crecimiento_log_drawdown":
        return crecimiento_log_con_drawdown(t, peso_drawdown)
    return CONTRIBUCIONES[nombre](t)
