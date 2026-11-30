"""Arma docs/presentacion.pdf (16:9) con las figuras y cifras de artifacts/ y docs/figuras/.

Uso: python docs/construir_presentacion.py (despues de main.py --prueba, code/experimentos.py y
docs/figuras_presentacion.py). Escribe docs/presentacion.html y lo imprime a PDF con Edge o Chrome
sin interfaz. Las cifras de las tablas se leen de los CSV; el texto de cada diapositiva esta aqui.
"""
from __future__ import annotations

import html
import shutil
import subprocess
from pathlib import Path

import pandas as pd

DOCS = Path(__file__).resolve().parent
RAIZ = DOCS.parent
ARTEFACTOS = RAIZ / "artifacts"
NAVEGADORES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
]

CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; color: #1A1A1A; }
.slide { width: 1280px; height: 720px; padding: 40px 60px 54px; position: relative; overflow: hidden;
         page-break-after: always; display: flex; flex-direction: column; }
.etiqueta { font-size: 15px; letter-spacing: .08em; text-transform: uppercase; color: #8A949C; margin-bottom: 6px; }
h1 { font-size: 52px; color: #1F3A5F; margin: 0 0 18px; line-height: 1.1; }
h2 { font-size: 32px; color: #1F3A5F; margin: 0 0 20px; line-height: 1.18; }
.cuerpo { flex: 1; display: grid; gap: 30px; min-height: 0; }
.dos { grid-template-columns: 1.6fr 1fr; }
.dos-iguales { grid-template-columns: 1fr 1fr; }
.una { grid-template-columns: 1fr; }
.figura { display: flex; align-items: center; justify-content: center; min-height: 0; }
.figura img { max-width: 100%; max-height: 520px; object-fit: contain; }
.rejilla { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.rejilla img { width: 100%; max-height: 255px; object-fit: contain; }
ul { margin: 0; padding-left: 24px; font-size: 22px; line-height: 1.38; }
li { margin-bottom: 12px; }
li b { color: #1F3A5F; }
table { border-collapse: collapse; font-size: 18px; width: 100%; }
th { background: #1F3A5F; color: white; padding: 7px 10px; text-align: right; font-weight: 600; }
th:first-child, td:first-child { text-align: left; }
td { padding: 6px 10px; border-bottom: 1px solid #DDE2E6; text-align: right; }
tr.destacada td { background: #FBEEDD; font-weight: 600; }
table.texto { font-size: 20px; } table.texto th, table.texto td { text-align: left; padding: 9px 12px; }
table.compacta { font-size: 15px; } table.compacta td, table.compacta th { padding: 4px 8px; }
.media .figura img { max-height: 330px; }
.nota { font-size: 15px; color: #5B6770; margin-top: 10px; }
.pie { position: absolute; left: 60px; right: 60px; bottom: 18px; font-size: 13px; color: #8A949C;
       display: flex; justify-content: space-between; }
.portada { justify-content: center; background: #1F3A5F; color: white; }
.portada h1 { color: white; font-size: 60px; }
.portada .sub { font-size: 26px; color: #C9D3DC; margin-bottom: 40px; }
.portada .equipo { font-size: 22px; line-height: 1.6; }
.portada .pie { color: #C9D3DC; }
.formula { font-family: "Cambria Math", "Times New Roman", serif; font-size: 22px; }
"""


def porcentaje(valor: float, decimales: int = 1) -> str:
    """Formatea una fraccion como porcentaje con signo."""
    return f"{valor * 100:+.{decimales}f}%"


def tabla_html(filas: list[list[str]], encabezado: list[str], destacadas: set[int] | None = None,
               texto: bool = False) -> str:
    """Tabla HTML sencilla; `destacadas` son indices de fila que se resaltan y `texto` alinea todo a la izquierda."""
    destacadas = destacadas or set()
    cabeza = "".join(f"<th>{html.escape(c)}</th>" for c in encabezado)
    cuerpo = "".join(
        f"<tr class='{'destacada' if i in destacadas else ''}'>" + "".join(f"<td>{c}</td>" for c in fila) + "</tr>"
        for i, fila in enumerate(filas)
    )
    clase = " class='texto'" if texto else ""
    return f"<table{clase}><thead><tr>{cabeza}</tr></thead><tbody>{cuerpo}</tbody></table>"


def lista(puntos: list[str]) -> str:
    """Lista de puntos; los puntos ya vienen como HTML."""
    return "<ul>" + "".join(f"<li>{p}</li>" for p in puntos) + "</ul>"


def imagen(ruta: str) -> str:
    """Figura relativa a docs/."""
    return f"<div class='figura'><img src='{ruta}'></div>"


def diapositiva(etiqueta: str, titulo: str, cuerpo: str, disposicion: str = "dos") -> str:
    """Una diapositiva con etiqueta (seccion y expositor), titulo-afirmacion y cuerpo."""
    return (f"<section class='slide'><div class='etiqueta'>{etiqueta}</div><h2>{titulo}</h2>"
            f"<div class='cuerpo {disposicion}'>{cuerpo}</div>{{pie}}</section>")


def construir_html(diapositivas: list[str]) -> str:
    """Documento completo con pie y numero de pagina (sin contar portada ni cierre)."""
    total = len(diapositivas) - 1
    paginas = []
    for numero, contenido in enumerate(diapositivas):
        pie = ("" if numero == 0 else
               f"<div class='pie'><span>Lab 04 · Equipo 4 · Microestructuras y Sistemas de Trading</span>"
               f"<span>{numero} / {total - 1}</span></div>")
        paginas.append(contenido.replace("{pie}", pie))
    return (f"<!doctype html><html lang='es'><head><meta charset='utf-8'><title>Lab 04 · Equipo 4</title>"
            f"<style>{CSS}</style></head><body>{''.join(paginas)}</body></html>")


def imprimir_pdf(origen: Path, destino: Path) -> None:
    """Imprime el HTML a PDF con el primer navegador Chromium que encuentre."""
    navegador = next((str(n) for n in NAVEGADORES if n.exists()), None) or shutil.which("chromium")
    if navegador is None:
        raise RuntimeError("no se encontro Edge, Chrome ni Chromium para imprimir el PDF")
    subprocess.run([navegador, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={destino}", origen.as_uri()], check=True, timeout=180)


def portada() -> str:
    """Diapositiva de portada."""
    return ("<section class='slide portada'><div class='etiqueta' style='color:#C9D3DC'>Laboratorio 04 · "
            "Módulo 4 — Reinforcement Learning</div><h1>Agente de reinforcement learning para BTCUSDT</h1>"
            "<div class='sub'>Formulación de Powell, entorno semi-Markov y evaluación walk-forward</div>"
            "<div class='equipo'>Equipo 4<br>Juan Pablo Barba González · Gian Carlo Campos Sayavedra · "
            "Ian Carlo Escalante Martínez</div>{pie}</section>").replace(
        "{pie}", "<div class='pie'><span>Microestructuras y Sistemas de Trading · ITESO · Otoño 2026</span>"
                 "<span>30 de noviembre de 2026</span></div>")


def diapositivas_de_diseno() -> list[str]:
    """Problema, datos, estado, formulación, parámetros y contribución (cifras de docs/secciones/)."""
    return [
        diapositiva("El problema · Juan Pablo", "¿Puede un agente de RL ganarle al mercado después de costos?", lista([
            "<b>BTCUSDT horario</b>, 2017-08 a 2026-04, solo el archivo de Canvas",
            "El agente decide <b>esperar, largo o corto</b> cuando está plano",
            "La posición se cierra por <b>24 h, stop de 2% o take-profit de 4%</b>",
            "Costo de <b>0.125% por lado</b> dentro de la recompensa",
            "Walk-forward de 4 folds; <b>la prueba se toca una sola vez</b>",
        ]) + "<div>" + tabla_html([["1", "2017-08 a 2021-12", "2022", "2023"], ["2", "2017-08 a 2022-12", "2023", "2024"],
                                   ["3", "2017-08 a 2023-12", "2024", "2025"], ["4", "2017-08 a 2024-12", "2025", "2026 (ene-abr)"]],
                                  ["Fold", "Entrenamiento", "Validación", "Prueba"]) + "</div>", "dos-iguales"),
        diapositiva("Datos · Gian", "El archivo tiene huecos y crecen justo en los años de prueba",
                    imagen("figuras/horas_faltantes.png") + lista([
                        "<b>506</b> filas repetidas y 672 marcas en microsegundos",
                        "Faltan <b>1,114 horas</b>: 987 en 2025 y 2026",
                        "Ventanas en <b>horas de calendario</b>, no en filas",
                        "Por filas, vol_168 saldría <b>6.9% más alta</b> en 2026",
                    ])),
        diapositiva("Pregunta 1 · Gian", "Once regímenes en el entrenamiento, de cuatro tipos distintos",
                    imagen("../artifacts/eda_regimenes.png") + lista([
                        "<b>Alcista extremo:</b> R1 +343%, vol. 130%",
                        "<b>Bajista largo:</b> R2 −82% y R8 −76%, casi un año",
                        "<b>Colapso rápido:</b> R6 −51% en 98 días",
                        "<b>Alcista tranquilo:</b> R9 +349%, vol. 43%",
                        "El fold 1 se prueba en una volatilidad que <b>nunca vio</b>",
                    ])),
        diapositiva("Pregunta 2 · Gian", "Los datos dicen cuánto se va a mover el precio, no hacia dónde",
                    imagen("../artifacts/eda_autocorrelacion.png") + lista([
                        "ACF del retorno: <b>−0.045</b>; de |r|: <b>0.31</b> y 0.14 a 168 h",
                        "Precio no estacionario, <b>retorno estacionario</b> (ADF y KPSS, 4 folds)",
                        "12 variables por <b>información mutua</b> sobre un piso de desplazamientos circulares",
                        "Spearman con |ret. 24 h|: <b>0.28 a 0.33</b>; con ret. 24 h: −0.04",
                        "Rechazada: <b>hora del día</b> (bajo el piso de MI)",
                    ])),
        diapositiva("Formulación de Powell · Ian", "El agente decide solo cuando está plano: un problema semi-Markov",
                    tabla_html([
                        ["Estado S = (R, I, B)", "R: capital, drawdown, horas plano · I: 12 variables de mercado · "
                                                 "B: volatilidad bayesiana con su incertidumbre"],
                        ["Decisión x", "{esperar, largo, corto} con todo el capital; sin cierre explícito"],
                        ["Exógena W", "la vela siguiente (OHLCV) y su marca de tiempo"],
                        ["Transición S<sup>M</sup>", "abre en la apertura de t+1 y recorre barras hasta horizonte, stop o take"],
                        ["Contribución C", "log(V<sub>cierre</sub>/V<sub>apertura</sub>) − λ·(drawdown que agrega la operación)"],
                        ["Objetivo", "max E[Σ γ<sup>n</sup> C] — DQN es VFA, PPO es PFA"],
                    ], ["Elemento", "En nuestro entorno"], texto=True) +
                    "<div class='nota'>Replay buffer: estado en la apertura, acción, contribución en el cierre, estado en el "
                    "cierre y duración real. SB3 descuenta 0.99 por transición, no por hora: esperar 24 h vale 0.79 y una "
                    "operación de 24 h 0.99, lo que empuja a operar de más. La creencia B se calcula pero no entra a la "
                    "observación: no mejoró en validación (−34.0% contra −31.9%).</div>", "una"),
        diapositiva("Parámetros · Ian", "Horizonte, stop y take-profit se eligieron para que las tres reglas actúen",
                    tabla_html([
                        ["Horizonte", "24 h de calendario", "6 h: 71% sale por tiempo · 72 h: mejora menor que el ruido"],
                        ["Stop-loss", "2%", "1%: 69% de salidas por stop · 5%: casi no actúa"],
                        ["Take-profit", "4%", "2%: triplica la ambigüedad · 8%: solo 5% de salidas"],
                        ["Intrabarra", "stop primero", "0.21% de operaciones ambiguas en el train"],
                        ["Cortos", "sí", "sin cortos la dispersión entre folds sube de 4.8 a 30.1 pts"],
                        ["Episodio", "30 días, inicio aleatorio", "7 y 90 días: menos de 1 punto de diferencia"],
                        ["Ruina", "50%, solo al entrenar", "con corte en evaluación todos quedaban topados en −50%"],
                    ], ["Parámetro", "Valor", "Alternativa rechazada y cifra"], texto=True), "una"),
        diapositiva("Pregunta 3 · Ian", "Contribución terminal con castigo al drawdown: el agente aprende a esperar",
                    imagen("figuras/contribucion_lambda.png") + lista([
                        "Se paga <b>al cierre</b>, en la transición de la decisión",
                        "Por paso: el crédito se diluye en 24 transiciones y se aprende a <b>rotar</b>",
                        "Terminal pura: en posición el <b>93%</b> del tiempo",
                        "λ = 2: el mayor que no deja a <b>ninguna corrida sin operar</b>",
                    ])),
    ]


PERIODOS = {1: "2023", 2: "2024", 3: "2025", 4: "2026 (ene-abr)"}


def tabla_folds(resumen: pd.DataFrame) -> str:
    """Agente elegido contra comprar y mantener en cada fold de prueba, con media y desviación."""
    filas = []
    for fold in ["1", "2", "3", "4", "media", "desv_est"]:
        agente = resumen[(resumen["fold"] == fold) & (resumen["politica"] == "agente_elegido")].iloc[0]
        referencia = resumen[(resumen["fold"] == fold) & (resumen["politica"] == "comprar_y_mantener")].iloc[0]
        nombres = {"media": "Media", "desv_est": "Desv. estándar"}
        nombre = nombres[fold] if fold in nombres else f"{fold} · {PERIODOS[int(fold)]}"
        if fold == "desv_est":
            filas.append([nombre, f"{agente['retorno_total'] * 100:.1f} pts", f"{agente['max_drawdown'] * 100:.1f} pts",
                          f"{agente['operaciones']:.0f}", f"{referencia['retorno_total'] * 100:.1f} pts"])
        else:
            filas.append([nombre, porcentaje(agente["retorno_total"]), porcentaje(agente["max_drawdown"]),
                          f"{agente['operaciones']:.0f}", porcentaje(referencia["retorno_total"])])
    return tabla_html(filas, ["Fold · prueba", "Agente", "Máx. DD", "Operaciones", "BTC"], destacadas={4})


def tabla_algoritmos(resumen: pd.DataFrame) -> str:
    """DQN contra PPO en prueba: media entre semillas por fold y luego media entre folds."""
    por_fold = resumen[resumen["fold"].isin(["1", "2", "3", "4"])].copy()
    por_fold["algoritmo"] = por_fold["politica"].str.extract(r"^(DQN|PPO)_")[0]
    por_fold = por_fold.dropna(subset=["algoritmo"])
    filas = []
    for algoritmo, grupo in por_fold.groupby("algoritmo"):
        medias = grupo.groupby("fold")[["retorno_total", "operaciones", "correlacion_btc"]].mean()
        dispersion = grupo.groupby("fold")["retorno_total"].std().mean()
        filas.append([algoritmo, porcentaje(medias["retorno_total"].mean()), f"{medias['retorno_total'].std() * 100:.1f} pts",
                      f"{dispersion * 100:.1f} pts", f"{medias['operaciones'].mean():.0f}", f"{medias['correlacion_btc'].mean():.2f}"])
    return tabla_html(filas, ["Algoritmo", "Retorno medio", "Desv. entre folds", "Desv. entre semillas",
                              "Operaciones", "Corr. con BTC"])


def tabla_sensibilidad(agregada: pd.DataFrame) -> str:
    """Media entre folds del agente elegido bajo cada supuesto."""
    nombres = {"base_stop_primero": "Base: stop primero", "take_profit_primero": "Take-profit primero",
               "retraso_1_barra": "Datos con 1 barra de retraso"}
    filas = [[nombres[escenario], porcentaje(f["retorno_total_mean"]), f"{f['sharpe_mean']:.2f}",
              f"{f['operaciones_mean']:.0f}", f"{f['pct_ambiguas_mean'] * 100:.2f}%"]
             for escenario, f in agregada.iterrows()]
    return tabla_html(filas, ["Supuesto (prueba, media de 4 folds)", "Retorno", "Sharpe", "Operaciones", "Ambiguas"],
                      destacadas={0})


def tabla_peores(peores: pd.DataFrame) -> str:
    """Las tres operaciones con mayor pérdida de la prueba y parte de su estado a la entrada."""
    filas = [[str(int(o["fold"])), str(o["fecha_entrada"])[:16], "largo" if o["lado"] == 1 else "corto",
              f"{o['precio_entrada']:,.0f} → {o['precio_salida']:,.0f}", o["razon_salida"],
              porcentaje(o["rendimiento_operacion"], 2)] for _, o in peores.iterrows()]
    return tabla_html(filas, ["Fold", "Entrada (UTC)", "Lado", "Precio", "Salida", "Resultado"]).replace(
        "<table>", "<table class='compacta'>")


def diapositivas_de_resultados(textos: dict[str, dict]) -> list[str]:
    """Entrenamiento, resultados por fold, benchmarks, operaciones, sensibilidad, ablación y fallas.

    `textos` trae el título y los puntos de cada diapositiva, escritos con las cifras de la corrida final.
    """
    resumen = pd.read_csv(ARTEFACTOS / "metrics_summary.csv", dtype={"fold": str})
    sensibilidad = pd.read_csv(ARTEFACTOS / "sensibilidad_prueba_agregada.csv", index_col=0)
    peores = pd.read_csv(ARTEFACTOS / "peores_operaciones.csv")
    t = textos
    return [
        diapositiva("Entrenamiento · Juan Pablo", t["entrenamiento"]["titulo"],
                    imagen(f"../artifacts/training_curves_fold_{t['entrenamiento']['fold']}.png") + lista(t["entrenamiento"]["puntos"])),
        diapositiva("Pregunta 4 · Juan Pablo", t["folds"]["titulo"],
                    imagen("figuras/capital_prueba.png") + f"<div>{tabla_folds(resumen)}"
                    f"<div class='nota'>{t['folds']['nota']}</div></div>", "dos"),
        diapositiva("Pregunta 5 · Juan Pablo", t["benchmarks"]["titulo"],
                    imagen("figuras/bruto_contra_costos.png") + lista(t["benchmarks"]["puntos"])),
        diapositiva("Análisis de operaciones · Gian", t["operaciones"]["titulo"],
                    f"<div class='media'>{imagen('../artifacts/mayor_drawdown_test.png')}{tabla_peores(peores)}</div>"
                    + lista(t["operaciones"]["puntos"])),
        diapositiva("Preguntas 6 y 7 · Ian", t["sensibilidad"]["titulo"],
                    f"<div>{tabla_sensibilidad(sensibilidad)}<div style='height:18px'></div>{tabla_algoritmos(resumen)}"
                    f"<div class='nota'>{t['sensibilidad']['nota']}</div></div>"
                    + imagen("figuras/ablacion_familias.png"), "dos-iguales"),
        diapositiva("Fallas de producción · Gian", t["fallas"]["titulo"], tabla_html(t["fallas"]["filas"],
                    ["Supuesto del simulador", "Qué pasa en la realidad", "Magnitud con nuestras cifras"], texto=True), "una"),
        diapositiva("Conclusiones · Juan Pablo", t["conclusiones"]["titulo"], lista(t["conclusiones"]["puntos"]), "una"),
    ]


def cierre() -> str:
    """Diapositiva de cierre."""
    return ("<section class='slide portada'><h1>Preguntas</h1><div class='sub'>Repositorio: "
            "github.com/JPBAG0/Lab04_MyST_Equipo4 · Reproducción: <code>python main.py --prueba</code></div>"
            "{pie}</section>").replace("{pie}", "<div class='pie'><span>Lab 04 · Equipo 4</span><span></span></div>")


def main(textos: dict[str, dict]) -> None:
    """Escribe docs/presentacion.html y docs/presentacion.pdf."""
    diapositivas = [portada(), *diapositivas_de_diseno(), *diapositivas_de_resultados(textos), cierre()]
    origen = DOCS / "presentacion.html"
    origen.write_text(construir_html(diapositivas), encoding="utf-8")
    imprimir_pdf(origen, DOCS / "presentacion.pdf")
    print(f"{len(diapositivas) - 2} diapositivas de contenido en docs/presentacion.pdf")


# Texto de las diapositivas de resultados, escrito con las cifras de la corrida final (29-nov-2026):
# metrics_summary.csv, trade_log_fold_k.csv, sensibilidad_prueba*.csv, peores_operaciones.csv y mayor_drawdown.csv.
TEXTOS = {
    "entrenamiento": {
        "fold": 3,
        "titulo": "Las seis corridas mejoran su recompensa, pero PPO lo logra dejando de operar",
        "puntos": [
            "<b>check_env</b> sin advertencias; el aleatorio pierde <b>53%</b> en prueba",
            "DQN y PPO, <b>3 semillas</b> por fold, 50,000 pasos, hiperparámetros de SB3",
            "PPO tiende a recompensa 0: <b>10 de 12</b> corridas no operan en validación",
            "Se elige con validación la mejor semilla de DQN: la <b>43</b> en los 4 folds",
        ],
    },
    "folds": {
        "titulo": "El agente pierde en los cuatro folds; el más débil es 2024",
        "nota": "2023 y 2024 son los folds más débiles: el agente fue 98% y 81% corto en años en que BTC subió 155% y "
                "120%. En 2026 fue 82% largo, operó 39 veces y perdió 6%. Dispersión entre semillas de DQN: de 1 a 31 "
                "puntos según el fold.",
    },
    "benchmarks": {
        "titulo": "No le gana a ningún benchmark ni al efectivo: lo que medimos es el costo de rotar",
        "puntos": [
            "Alfa contra comprar y mantener: <b>−93 pts</b> de media (de −195 a +5)",
            "<b>Siempre plano (0%)</b> le gana en los 4 folds",
            "Bruto por operación en prueba: −0.24%, −0.08%, +0.13% y +0.12%; costo: <b>0.25%</b>",
            "Le gana a comprar y mantener solo en 2026, cuando BTC <b>cayó</b>",
            "Indexar al S&amp;P 500 gana <b>+16.9%</b> de media; alfa contra él: <b>−45 pts</b> (de −68 a −10)",
        ],
    },
    "operaciones": {
        "titulo": "Las tres peores operaciones son cortos que tocaron el stop",
        "puntos": [
            "Mayor drawdown: 2024, <b>−48%</b>, sangrado lento todo el año",
            "Peor operación: corto del 12-mar-2026, el precio <b>brincó el stop</b>: −3.1%; los otros 171 stops empatan en −2.25%",
            "Entró tras caídas fuertes (RSI −2 desv.) y tras subidas: <b>sin lógica de dirección</b>",
            "Correlación con BTC: <b>−0.19</b> de media; −0.37 en 2024: un corto filtrado",
            "Cambiar: tendencia de semanas en el estado y stop según la volatilidad estimada",
        ],
    },
    "sensibilidad": {
        "titulo": "El resultado no depende del supuesto intrabarra y no empeora con una hora de retraso",
        "nota": "Ninguna operación de prueba tocó stop y take-profit en la misma barra. Que el retraso no empeore indica que "
                "el agente no usa información de corto plazo. PPO converge a siempre plano. Ablación: sin volatilidad o "
                "sin actividad empeora; sin tendencia opera 77 veces al año y pierde menos.",
    },
    "fallas": {
        "titulo": "El simulador supone ejecución gratis, instantánea y perfecta: así cambiaría el resultado",
        "filas": [
            ["Ejecución: todo el capital en la apertura o justo en el stop",
             "Con tamaño hay impacto; un stop se brinca si el precio salta",
             "1 de 172 stops se brincó (−3.1%). Deslizar 0.05% por lado son ~13 pts más de pérdida por fold"],
            ["Latencia: decide al cierre y llena en la apertura siguiente",
             "2 s de inferencia caben en una hora; el riesgo es el dato tarde",
             "En 2 s el precio se mueve ~0.02%. Con 1 barra de retraso: −23.3% contra −28.5%"],
            ["Capacidad: el precio no reacciona a nuestras órdenes",
             "50 fondos iguales entrarían a la misma apertura, contra ellos mismos",
             "No hay ventaja que repartir: el bruto es menor que el costo aun para uno solo"],
            ["Régimen: el futuro se parece al entrenamiento",
             "Un año como 2018 o 2022 cambia volatilidad y tendencia",
             "En 2022 ganó +8% y en 2023-2024 perdió 40-45%: lo decide la dirección del año"],
        ],
    },
    "conclusiones": {
        "titulo": "Conclusión: el agente no tiene ventaja, y el diseño nos permitió demostrarlo",
        "puntos": [
            "Pierde <b>−28.5% ± 17.6</b> en prueba; quedarse en efectivo le gana en los 4 folds",
            "La ganancia bruta es menor que el costo de <b>0.25%</b> por vuelta: medimos costo de rotación",
            "Su resultado lo decide la <b>dirección del año</b>: es un corto filtrado",
            "Las variables predicen <b>magnitud, no dirección</b>; lo racional es operar poco, y PPO llegó solo a eso",
            "Siguiente paso: tamaño según volatilidad, descuento por duración real y costo de oportunidad",
        ],
    },
}


if __name__ == "__main__":
    main(TEXTOS)
