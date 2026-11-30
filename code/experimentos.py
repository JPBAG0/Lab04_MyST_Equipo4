"""Experimentos de diseno del entorno: contribucion, creencia y parametros de la posicion (3.2 a 3.4).

Dos partes:
1. `estadisticas_parametros`: sin RL, solo con el entrenamiento de cada fold. Abre una operacion en
   cada barra (larga y corta) y mide razones de salida, ambiguedad intrabarra y P&L neto para una
   rejilla de horizonte, stop y take-profit. Es lo que sustenta los valores por defecto del entorno.
2. `comparar_en_validacion`: entrena DQN por fold y semilla con cada variante de diseno y la evalua
   en validacion. En la evaluacion se desactiva el corte por ruina (fraccion_ruina = 0) para que la
   politica recorra el ano completo y el resultado no quede topado en -50%.

Uso: python code/experimentos.py [--rapido]. Escribe en artifacts/.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from creencia import elegir_delta
from data import FAMILIAS, FOLDS, SEED, DatosFold, Tramo, cargar_precios, preparar_fold
from env import ParametrosEnv, TradingEnv
from evaluate import evaluar
from reward import COSTO_POR_LADO
from train import LARGO_EPISODIO, entrenar, politica_de

ARTEFACTOS = Path(__file__).resolve().parents[1] / "artifacts"
SEMILLAS = [SEED, SEED + 1, SEED + 2]
PASOS = 50_000
BASE = ParametrosEnv(contribucion="crecimiento_log")  # las variantes de la primera ronda parten de la terminal pura

# Cada variante cambia una sola decision respecto de la base.
VARIANTES: dict[str, dict] = {
    "base": {},
    "drawdown_0.5": {"contribucion": "crecimiento_log_drawdown", "peso_drawdown": 0.5},
    "drawdown_1": {"contribucion": "crecimiento_log_drawdown", "peso_drawdown": 1.0},
    "drawdown_2": {"contribucion": "crecimiento_log_drawdown", "peso_drawdown": 2.0},
    "con_creencia": {"con_creencia": True},
    "sin_cortos": {"permite_cortos": False},
    "episodio_7_dias": {"largo_episodio": 24 * 7},
    "episodio_90_dias": {"largo_episodio": 24 * 90},
    "horizonte_72": {"horizonte": 72},
    # Segunda ronda, despues de ver la primera: donde se satura la penalizacion y combinaciones.
    "drawdown_4": {"contribucion": "crecimiento_log_drawdown", "peso_drawdown": 4.0},
    "drawdown_8": {"contribucion": "crecimiento_log_drawdown", "peso_drawdown": 8.0},
    "drawdown_2_creencia": {"contribucion": "crecimiento_log_drawdown", "peso_drawdown": 2.0, "con_creencia": True},
    "drawdown_2_horizonte_72": {"contribucion": "crecimiento_log_drawdown", "peso_drawdown": 2.0, "horizonte": 72},
    # Ablacion (pregunta 7): el diseno elegido (drawdown_2) sin una familia de variables del estado a la vez.
    **{f"sin_{familia}": {"contribucion": "crecimiento_log_drawdown", "peso_drawdown": 2.0, "quitar_familia": familia}
       for familia in ("retorno", "volatilidad", "tendencia", "actividad")},
}

# Rejilla de un factor a la vez alrededor de la base (24 h, 2%, 4%).
REJILLA = (
    [{"horizonte": h, "stop": 0.02, "take": 0.04} for h in (6, 12, 24, 48, 72)]
    + [{"horizonte": 24, "stop": s, "take": 0.04} for s in (0.01, 0.03, 0.05)]
    + [{"horizonte": 24, "stop": 0.02, "take": t} for t in (0.02, 0.06, 0.08)]
)


# ---------------------------------------------------------------------------------------------
# 1. Estadisticas de la posicion con el entrenamiento
# ---------------------------------------------------------------------------------------------
def operar_en_cada_barra(precios: pd.DataFrame, lado: int, horizonte: int, stop: float, take: float,
                         costo: float = COSTO_POR_LADO) -> pd.DataFrame:
    """Simula, vectorizado, una operacion que entra en la apertura de cada barra con las reglas del entorno.

    Usa ventanas de `horizonte` filas: en los trenes (2017-2024) una ventana de 24 filas abarca mas
    de 24 horas en a lo mas 2.2% de las barras (seccion de datos), asi que la diferencia con el
    horizonte en horas del entorno es despreciable aqui.
    """
    o, h, l, c = (precios[col].to_numpy(float) for col in ("open", "high", "low", "close"))
    n = len(o) - horizonte
    idx = np.arange(n)[:, None] + np.arange(horizonte)[None, :]
    entrada = o[:n]
    pstop, ptake = entrada * (1 - lado * stop), entrada * (1 + lado * take)
    O, H, L = o[idx], h[idx], l[idx]
    adverso, favorable = (L, H) if lado == 1 else (H, L)
    abre_stop = lado * (O - pstop[:, None]) <= 0
    abre_take = lado * (O - ptake[:, None]) >= 0
    abre_stop[:, 0] = abre_take[:, 0] = False  # en la barra de entrada se abre al precio de entrada
    toca_stop = lado * (adverso - pstop[:, None]) <= 0
    toca_take = lado * (favorable - ptake[:, None]) >= 0
    evento = abre_stop | abre_take | toca_stop | toca_take
    hay = evento.any(axis=1)
    k = np.where(hay, evento.argmax(axis=1), horizonte - 1)
    fila = np.arange(n)
    salida = c[fila + k]
    razon = np.full(n, "horizonte", dtype=object)
    ambigua = np.zeros(n, dtype=bool)
    por_apertura_stop, por_apertura_take = abre_stop[fila, k] & hay, abre_take[fila, k] & hay
    salida = np.where(por_apertura_stop | por_apertura_take, O[fila, k], salida)
    razon[por_apertura_stop], razon[por_apertura_take] = "stop", "take_profit"
    intrabarra = hay & ~por_apertura_stop & ~por_apertura_take
    ts, tt = toca_stop[fila, k] & intrabarra, toca_take[fila, k] & intrabarra
    ambigua = ts & tt
    salida = np.where(ts, pstop, np.where(tt, ptake, salida))  # stop primero si ambos
    razon[tt & ~ts], razon[ts] = "take_profit", "stop"
    bruto = lado * (salida / entrada - 1.0)
    neto = bruto - costo * (1.0 + salida / entrada)
    return pd.DataFrame({"razon": razon, "ambigua": ambigua, "duracion": k + 1, "bruto": bruto, "neto": neto})


def estadisticas_parametros(precios: pd.DataFrame) -> pd.DataFrame:
    """Tabla por fold, lado y combinacion de la rejilla, con datos solo del entrenamiento."""
    filas = []
    for fold, fechas in FOLDS.items():
        train = precios.loc[fechas["train"][0]: fechas["train"][1]]
        for combo in REJILLA:
            for lado, nombre in ((1, "largo"), (-1, "corto")):
                ops = operar_en_cada_barra(train, lado, **combo)
                ambiguas = ops[ops["ambigua"]]
                filas.append({
                    "fold": fold, "lado": nombre, **combo,
                    "operaciones": len(ops),
                    "pct_horizonte": (ops["razon"] == "horizonte").mean(),
                    "pct_stop": (ops["razon"] == "stop").mean(),
                    "pct_take": (ops["razon"] == "take_profit").mean(),
                    "pct_ambiguas": ops["ambigua"].mean(),
                    # Bajo el supuesto contrario (take primero), la operacion ambigua gana take en vez de perder stop.
                    "cambio_neto_take_primero": (combo["take"] + combo["stop"]) * len(ambiguas) / len(ops),
                    "duracion_media": ops["duracion"].mean(),
                    "bruto_medio": ops["bruto"].mean(),
                    "neto_medio": ops["neto"].mean(),
                    "abs_bruto_mediano": ops["bruto"].abs().median(),
                    "pct_neto_positivo": (ops["neto"] > 0).mean(),
                })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------------------------
# 2. Variantes de diseno entrenadas y evaluadas en validacion
# ---------------------------------------------------------------------------------------------
def diagnostico(bitacora: pd.DataFrame, precios: pd.DataFrame, capital: float) -> dict[str, float]:
    """Como opera la politica: exposicion, lado, razones de salida y drawdown dentro de la operacion."""
    if bitacora.empty:
        return {"pct_tiempo_en_posicion": 0.0, "pct_cortos": np.nan, "pct_salida_stop": np.nan,
                "pct_salida_take": np.nan, "pct_salida_horizonte": np.nan, "dd_intraoperacion_medio": np.nan}
    barras = bitacora["duracion_barras"].sum()
    return {
        "pct_tiempo_en_posicion": barras / len(precios),
        "pct_cortos": (bitacora["lado"] == -1).mean(),
        "pct_salida_stop": (bitacora["razon_salida"] == "stop").mean(),
        "pct_salida_take": (bitacora["razon_salida"] == "take_profit").mean(),
        "pct_salida_horizonte": (bitacora["razon_salida"] == "horizonte").mean(),
        "dd_intraoperacion_medio": (1.0 - bitacora["peor_capital"] / bitacora["nocional"]).mean(),
    }


def quitar_familia(datos: DatosFold, familia: str | None) -> DatosFold:
    """Quita de las observaciones de los tres tramos las variables de una familia (ablacion)."""
    if familia is None:
        return datos
    tramos = {nombre: Tramo(t.precios, t.observaciones.drop(columns=FAMILIAS[familia], errors="ignore"))
              for nombre, t in datos.tramos.items()}
    return DatosFold(fold=datos.fold, normalizador=datos.normalizador, tramos=tramos)


def correr_variante(trabajo: tuple[str, int, int, int]) -> dict:
    """Entrena y evalua en validacion una variante en un fold y una semilla."""
    variante, fold, semilla, pasos = trabajo
    cambios = dict(VARIANTES[variante])
    con_creencia = cambios.pop("con_creencia", False)
    largo = cambios.pop("largo_episodio", LARGO_EPISODIO)
    familia = cambios.pop("quitar_familia", None)
    parametros = replace(BASE, **cambios)
    precios = cargar_precios()
    datos = quitar_familia(preparar_fold(precios, fold, con_creencia=con_creencia), familia)
    carpeta = ARTEFACTOS / "modelos" / "experimentos" / variante
    carpeta.mkdir(parents=True, exist_ok=True)
    modelo = entrenar(datos, semilla, "DQN", pasos, parametros, carpeta, largo_episodio=largo)
    val = datos.tramos["val"]
    evaluacion = replace(parametros, fraccion_ruina=0.0)
    env = TradingEnv(val.precios, val.observaciones.to_numpy(), evaluacion)
    resultado, bitacora, _ = evaluar(env, politica_de(modelo), val.precios, SEED)
    return {"variante": variante, "fold": fold, "semilla": semilla, **resultado,
            **diagnostico(bitacora, val.precios, parametros.capital_inicial)}


def descomponer_variante(trabajo: tuple[str, int, int]) -> dict:
    """Recarga un modelo ya entrenado y separa su resultado en validacion en P&L bruto y costos por operacion."""
    from stable_baselines3 import DQN

    variante, fold, semilla = trabajo
    cambios = dict(VARIANTES[variante])
    con_creencia = cambios.pop("con_creencia", False)
    cambios.pop("largo_episodio", None)
    familia = cambios.pop("quitar_familia", None)
    parametros = replace(BASE, **cambios, fraccion_ruina=0.0)
    val = quitar_familia(preparar_fold(cargar_precios(), fold, con_creencia=con_creencia), familia).tramos["val"]
    modelo = DQN.load(ARTEFACTOS / "modelos" / "experimentos" / variante / f"DQN_fold{fold}_semilla{semilla}")
    env = TradingEnv(val.precios, val.observaciones.to_numpy(), parametros)
    _, bitacora, _ = evaluar(env, politica_de(modelo), val.precios, SEED)
    if bitacora.empty:
        return {"variante": variante, "fold": fold, "semilla": semilla, "operaciones": 0}
    return {"variante": variante, "fold": fold, "semilla": semilla, "operaciones": len(bitacora),
            "bruto_medio": (bitacora["pnl_bruto"] / bitacora["nocional"]).mean(),
            "costo_medio": (bitacora["costos"] / bitacora["nocional"]).mean(),
            "neto_medio": (bitacora["pnl_neto"] / bitacora["nocional"]).mean(),
            "bruto_total": (bitacora["pnl_bruto"] / bitacora["nocional"]).sum(),
            "costo_total": (bitacora["costos"] / bitacora["nocional"]).sum()}


def comparar_en_validacion(pasos: int, folds: list[int], semillas: list[int], variantes: list[str]) -> pd.DataFrame:
    """Corre todas las combinaciones en paralelo y regresa una fila por variante, fold y semilla."""
    trabajos = [(v, f, s, pasos) for v in variantes for f in folds for s in semillas]
    with Pool(max(1, min(len(trabajos), (os.cpu_count() or 2) - 1))) as pool:
        return pd.DataFrame(pool.map(correr_variante, trabajos))


def resumir_variantes(tabla: pd.DataFrame) -> pd.DataFrame:
    """Media entre semillas por fold y luego media y desviacion entre folds, por variante."""
    columnas = ["retorno_total", "sharpe", "max_drawdown", "operaciones", "hit_rate",
                "pct_tiempo_en_posicion", "pct_cortos", "pct_salida_stop", "dd_intraoperacion_medio"]
    por_fold = tabla.groupby(["variante", "fold"])[columnas].mean()
    dispersion_semillas = tabla.groupby(["variante", "fold"])["retorno_total"].std().groupby("variante").mean()
    resumen = por_fold.groupby("variante").agg(["mean", "std"])
    resumen.columns = [f"{c}_{e}" for c, e in resumen.columns]
    resumen["retorno_std_entre_semillas"] = dispersion_semillas
    return resumen.reindex([v for v in VARIANTES if v in resumen.index])


def tabla_delta(precios: pd.DataFrame) -> pd.DataFrame:
    """Log-verosimilitud predictiva de cada delta de la creencia con el train completo de los folds 1 y 4."""
    return pd.concat([elegir_delta(precios.loc[: FOLDS[k]["train"][1] + " 23:00"]).assign(fold=k) for k in (1, 4)],
                     ignore_index=True)


def main() -> None:
    """Escribe parametros_train.csv, creencia_delta.csv, variantes_validacion.csv y variantes_resumen.csv."""
    argumentos = argparse.ArgumentParser(description="Experimentos de diseno del entorno")
    argumentos.add_argument("--rapido", action="store_true")
    argumentos.add_argument("--solo-parametros", action="store_true")
    argumentos.add_argument("--variantes", nargs="*", help="corre solo estas variantes y las agrega a la tabla")
    argumentos.add_argument("--descomponer", action="store_true", help="P&L bruto contra costos de los modelos ya entrenados")
    opciones = argumentos.parse_args()
    ARTEFACTOS.mkdir(exist_ok=True)
    if opciones.descomponer:
        trabajos = [(v, f, s) for v in VARIANTES for f in FOLDS for s in SEMILLAS]
        with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
            tabla = pd.DataFrame(pool.map(descomponer_variante, trabajos))
        tabla.to_csv(ARTEFACTOS / "variantes_bruto_y_costos.csv", index=False)
        print(tabla.groupby("variante")[["operaciones", "bruto_medio", "costo_medio", "neto_medio"]].mean())
        return
    estadisticas_parametros(cargar_precios()).to_csv(ARTEFACTOS / "parametros_train.csv", index=False)
    tabla_delta(cargar_precios()).to_csv(ARTEFACTOS / "creencia_delta.csv", index=False)
    if opciones.solo_parametros:
        return
    ruta = ARTEFACTOS / "variantes_validacion.csv"
    if opciones.rapido:
        tabla = comparar_en_validacion(2_000, [1], [SEED], list(VARIANTES))
    elif opciones.variantes:
        nuevas = comparar_en_validacion(PASOS, list(FOLDS), SEMILLAS, opciones.variantes)
        previa = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame()
        tabla = pd.concat([previa[~previa.get("variante", pd.Series(dtype=str)).isin(opciones.variantes)], nuevas])
    else:
        tabla = comparar_en_validacion(PASOS, list(FOLDS), SEMILLAS, list(VARIANTES))
    tabla.to_csv(ruta, index=False)
    resumir_variantes(tabla).to_csv(ARTEFACTOS / "variantes_resumen.csv")
    print(resumir_variantes(tabla)[["retorno_total_mean", "retorno_total_std", "sharpe_mean", "operaciones_mean"]])


if __name__ == "__main__":
    main()
