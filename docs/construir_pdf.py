"""Arma docs/reporte.pdf y docs/walkthrough.pdf a partir de las secciones en Markdown de docs/secciones/.

Uso: python docs/construir_pdf.py

Soporta el subconjunto de Markdown que usan las secciones: encabezados (#, ##, ###), parrafos,
listas con guion o numeradas (con un nivel de anidacion), tablas con barras, imagenes
![pie](ruta), codigo en linea con comillas invertidas y formulas en bloque entre $$ ... $$,
que se dibujan con el mathtext de matplotlib. Las lineas "Autor: ..." de los borradores se omiten.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

DOCS = Path(__file__).resolve().parent
SECCIONES = DOCS / "secciones"
ANCHO = letter[0] - 4.4 * cm

REPORTE = {
    "salida": "reporte.pdf",
    "titulo": "Agente de reinforcement learning para BTCUSDT",
    "subtitulo": "Laboratorio 04 · Reporte ejecutivo",
    "secciones": ["resumen.md", "datos.md", "seleccion_variables.md", "formulacion.md", "contribucion.md",
                  "parametros.md", "resultados.md", "fallas_produccion.md", "preguntas.md"],
}
WALKTHROUGH = {
    "salida": "walkthrough.pdf",
    "titulo": "Recorrido del código",
    "subtitulo": "Laboratorio 04 · Estructura, decisiones de implementación y elecciones no evidentes",
    "secciones": ["walkthrough.md"],
}
EQUIPO = "Equipo 4: Juan Pablo Barba González, Gian Carlo Campos Sayavedra e Ian Carlo Escalante Martínez"
CURSO = "Microestructuras y Sistemas de Trading · ITESO · Otoño 2026"

AZUL, GRIS, TINTA = colors.HexColor("#1F3A5F"), colors.HexColor("#5B6770"), colors.HexColor("#1A1A1A")


def registrar_fuentes() -> None:
    """Usa DejaVu (incluida en matplotlib) para tener griegas, acentos y simbolos matematicos."""
    base = Path(font_manager.findfont("DejaVu Sans")).parent
    pdfmetrics.registerFont(TTFont("Texto", str(base / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("Mono", str(base / "DejaVuSansMono.ttf")))


def estilos() -> dict[str, ParagraphStyle]:
    """Jerarquia por tamano y color, sin negritas ni cursivas."""
    cuerpo = ParagraphStyle("cuerpo", fontName="Texto", fontSize=9.5, leading=13.5, textColor=TINTA, spaceAfter=5)
    return {
        "cuerpo": cuerpo,
        "h1": ParagraphStyle("h1", parent=cuerpo, fontSize=16, leading=20, textColor=AZUL, spaceBefore=6, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=cuerpo, fontSize=12.5, leading=16, textColor=AZUL, spaceBefore=10, spaceAfter=5),
        "h3": ParagraphStyle("h3", parent=cuerpo, fontSize=10.5, leading=14, textColor=GRIS, spaceBefore=8, spaceAfter=4),
        "celda": ParagraphStyle("celda", parent=cuerpo, fontSize=7.8, leading=10, spaceAfter=0),
        "encabezado": ParagraphStyle("encabezado", parent=cuerpo, fontSize=7.8, leading=10, spaceAfter=0,
                                     textColor=colors.white),
        "pie": ParagraphStyle("pie", parent=cuerpo, fontSize=8, leading=10, textColor=GRIS, alignment=TA_CENTER),
        "titulo": ParagraphStyle("titulo", parent=cuerpo, fontSize=22, leading=28, textColor=AZUL, alignment=TA_CENTER),
        "subtitulo": ParagraphStyle("subtitulo", parent=cuerpo, fontSize=12, leading=16, textColor=GRIS,
                                    alignment=TA_CENTER),
    }


def en_linea(texto: str) -> str:
    """Escapa HTML y convierte `codigo` a monoespaciada; quita los marcadores de negrita y cursiva."""
    texto = texto.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    texto = re.sub(r"`([^`]+)`", r'<font name="Mono" size="8.5">\1</font>', texto)
    texto = re.sub(r"\*\*([^*]+)\*\*", r"\1", texto)
    texto = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"\1", texto)
    texto = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", texto)
    return texto


def formula(tex: str) -> Image:
    """Dibuja una formula en bloque con mathtext y la regresa como imagen."""
    tex = tex.strip()
    for a, b in [(r"\tfrac", r"\frac"), (r"\Big", ""), (r"\big", ""), (r"\,", r"\ ")]:
        tex = tex.replace(a, b)
    tex = re.sub(r"\\text\{([^}]*)\}", lambda m: r"\mathrm{" + m.group(1).replace(" ", r"\ ") + "}", tex)
    figura = plt.figure(figsize=(0.01, 0.01))
    figura.text(0, 0, f"${tex}$", fontsize=12.5, color="#1A1A1A")
    buffer = io.BytesIO()
    figura.savefig(buffer, format="png", dpi=220, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(figura)
    buffer.seek(0)
    imagen = Image(buffer)
    puntos = 72 / 220  # de pixeles a 220 dpi a puntos
    escala = puntos * min(1.0, ANCHO / (imagen.imageWidth * puntos))
    imagen.drawWidth, imagen.drawHeight = imagen.imageWidth * escala, imagen.imageHeight * escala
    return imagen


def imagen(ruta: Path, pie: str, e: dict) -> list:
    """Figura a todo el ancho util con su pie."""
    figura = Image(str(ruta))
    escala = ANCHO / figura.imageWidth
    figura.drawWidth, figura.drawHeight = ANCHO, figura.imageHeight * escala
    if figura.drawHeight > 15 * cm:
        factor = 15 * cm / figura.drawHeight
        figura.drawWidth, figura.drawHeight = figura.drawWidth * factor, 15 * cm
    return [KeepTogether([figura, Paragraph(en_linea(pie), e["pie"]), Spacer(1, 6)])]


def tabla(filas: list[str], e: dict) -> Table:
    """Tabla con encabezado sombreado; el ancho de cada columna sigue la longitud de su texto."""
    celdas = [[c.strip() for c in fila.strip().strip("|").split("|")] for fila in filas]
    celdas = [fila for fila in celdas if not all(re.fullmatch(r":?-{2,}:?", c) for c in fila)]
    n = max(len(f) for f in celdas)
    celdas = [f + [""] * (n - len(f)) for f in celdas]
    largos = [max(min(len(f[j]), 60) for f in celdas) + 4 for j in range(n)]
    anchos = [ANCHO * largo / sum(largos) for largo in largos]
    datos = [[Paragraph(en_linea(c), e["encabezado"] if i == 0 else e["celda"]) for c in f] for i, f in enumerate(celdas)]
    t = Table(datos, colWidths=anchos, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), AZUL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F4F7")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D1D9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t


def lista(elementos: list[tuple[int, str]], numerada: bool, e: dict) -> ListFlowable:
    """Lista con un nivel de anidacion: (nivel, texto)."""
    items, i = [], 0
    while i < len(elementos):
        _, texto = elementos[i]
        hijos = []
        while i + 1 < len(elementos) and elementos[i + 1][0] > 0:
            hijos.append(ListItem(Paragraph(en_linea(elementos[i + 1][1]), e["cuerpo"]), leftIndent=12))
            i += 1
        contenido = [Paragraph(en_linea(texto), e["cuerpo"])]
        if hijos:
            contenido.append(ListFlowable(hijos, bulletType="bullet", start="–", leftIndent=12, bulletFontName="Texto"))
        items.append(ListItem(contenido, leftIndent=14))
        i += 1
    if numerada:
        return ListFlowable(items, bulletType="1", leftIndent=14, bulletFontName="Texto", bulletFontSize=9.5)
    return ListFlowable(items, bulletType="bullet", start="•", leftIndent=14, bulletFontName="Texto")


def convertir(ruta: Path, e: dict) -> list:
    """Convierte un archivo Markdown en flowables de reportlab."""
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    salida, parrafo, i = [], [], 0

    def cerrar_parrafo() -> None:
        if parrafo:
            salida.append(Paragraph(en_linea(" ".join(parrafo)), e["cuerpo"]))
            parrafo.clear()

    while i < len(lineas):
        linea = lineas[i]
        quitada = linea.strip()
        if quitada.startswith("Autor:") or not quitada:
            cerrar_parrafo()
            i += 1
            continue
        if quitada.startswith("#"):
            cerrar_parrafo()
            nivel = len(quitada) - len(quitada.lstrip("#"))
            salida.append(Paragraph(en_linea(quitada[nivel:].strip()), e[f"h{min(nivel, 3)}"]))
        elif quitada.startswith("$$"):
            cerrar_parrafo()
            tex = quitada[2:]
            while not tex.rstrip().endswith("$$"):
                i += 1
                tex += " " + lineas[i].strip()
            salida.append(formula(tex.rstrip()[:-2]))
            salida.append(Spacer(1, 4))
        elif quitada.startswith("!["):
            cerrar_parrafo()
            pie, destino = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", quitada).groups()
            salida += imagen((ruta.parent / destino).resolve(), pie, e)
        elif quitada.startswith("|"):
            cerrar_parrafo()
            filas = []
            while i < len(lineas) and lineas[i].strip().startswith("|"):
                filas.append(lineas[i])
                i += 1
            salida += [tabla(filas, e), Spacer(1, 6)]
            continue
        elif re.match(r"^(\s*)([-*]|\d+\.)\s", linea):
            cerrar_parrafo()
            numerada = bool(re.match(r"^\s*\d+\.", linea))
            elementos = []
            while i < len(lineas) and (re.match(r"^(\s*)([-*]|\d+\.)\s", lineas[i])
                                       or (lineas[i].startswith("  ") and lineas[i].strip() and elementos)):
                actual = lineas[i]
                marca = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", actual)
                if marca:
                    elementos.append((1 if len(marca.group(1)) >= 2 else 0, marca.group(3)))
                else:
                    nivel, texto = elementos[-1]
                    elementos[-1] = (nivel, texto + " " + actual.strip())
                i += 1
            salida.append(lista(elementos, numerada, e))
            continue
        else:
            parrafo.append(quitada)
        i += 1
    cerrar_parrafo()
    return salida


def portada(documento: dict, e: dict) -> list:
    """Portada con titulo, equipo y curso."""
    return [Spacer(1, 6 * cm), Paragraph(documento["titulo"], e["titulo"]), Spacer(1, 10),
            Paragraph(documento["subtitulo"], e["subtitulo"]), Spacer(1, 2.5 * cm),
            Paragraph(EQUIPO, e["subtitulo"]), Spacer(1, 6), Paragraph(CURSO, e["subtitulo"]), PageBreak()]


def numerar(canvas, doc) -> None:
    """Numero de pagina al pie, salvo en la portada."""
    if doc.page > 1:
        canvas.setFont("Texto", 8)
        canvas.setFillColor(GRIS)
        canvas.drawCentredString(letter[0] / 2, 1.2 * cm, str(doc.page))


def construir(documento: dict) -> Path:
    """Escribe el PDF con las secciones que existan, en el orden indicado."""
    e = estilos()
    historia = portada(documento, e)
    existentes = [SECCIONES / s for s in documento["secciones"] if (SECCIONES / s).exists()]
    for k, ruta in enumerate(existentes):
        historia += convertir(ruta, e)
        if k < len(existentes) - 1:
            historia.append(PageBreak())
    destino = DOCS / documento["salida"]
    pdf = SimpleDocTemplate(str(destino), pagesize=letter, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2.0 * cm, bottomMargin=2.0 * cm, title=documento["titulo"],
                            author="Equipo 4", subject=CURSO, creator="", producer="")
    pdf.build(historia, onFirstPage=numerar, onLaterPages=numerar)
    return destino


def main() -> None:
    registrar_fuentes()
    for documento in (REPORTE, WALKTHROUGH):
        print(construir(documento))


if __name__ == "__main__":
    main()
