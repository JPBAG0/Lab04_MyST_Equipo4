# Lab 04 — Agente de Reinforcement Learning para BTCUSDT

Microestructura y Sistemas de Trading, ITESO, Otoño 2026. Equipo 4.

**Estado (25-nov-2026): esqueleto.** El entorno, la contabilidad, las cuatro pruebas y la corrida de punta a punta ya funcionan. Los parámetros de diseño son provisionales y faltan los análisis y artefactos listados al final.

## Integrantes
| Integrante | GitHub | Responsabilidad |
|---|---|---|
| Juan Pablo Barba González | JPBAG0 | PENDIENTE |
| Gian Carlo Campos Sayavedra | GCCS11 | PENDIENTE |
| Ian Carlo Escalante Martínez | ianmartinez01 | PENDIENTE |

## Nivel de alcance
PENDIENTE. El enunciado pide declararlo y no define los niveles.

## Instalación
Python 3.12. Desde la carpeta del repositorio:

```
python -m venv .venv
.venv\Scripts\activate          # en macOS o Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducción
```
python main.py
```

`python main.py --rapido` corre un fold, una semilla y 2,000 pasos para comprobar que todo conecta. Las pruebas se corren con `python -m pytest -q tests`.

`python main.py --prueba` agrega la evaluación en el conjunto de prueba (`trade_log_fold_k.csv`, `equity_curves_test_fold_k.png` y `metrics_summary.csv`). No corre por omisión: la prueba se toca una sola vez, con los hiperparámetros congelados. El agente que va a prueba en cada fold es la semilla con mayor retorno en validación.

## Estructura
```
Lab04_MyST_Equipo4/
├── main.py            punto de entrada único
├── code/
│   ├── data.py        carga, variables causales, folds y normalización por fold
│   ├── env.py         entorno Gymnasium semi-Markov
│   ├── reward.py      contabilidad de la operación y funciones de contribución
│   ├── train.py       entrenamiento SB3 por fold y semilla, con metadatos
│   ├── evaluate.py    líneas base, curva de capital, métricas y benchmarks
│   └── plots.py       figuras
├── data/              Binance_BTCUSDT_1h.csv, tal como está en Canvas
├── artifacts/         artefactos que genera main.py
├── tests/             las cuatro pruebas obligatorias
└── docs/              reporte.pdf, walkthrough.pdf y presentacion.pdf
```

`code/` no es un paquete (no lleva `__init__.py`) porque su nombre choca con el módulo `code` de la biblioteca estándar de Python. `main.py` y `tests/conftest.py` agregan esa carpeta a la ruta de importación.

## Convenciones del simulador
- La decisión en t usa barras hasta t y se ejecuta en la apertura de t+1.
- El agente decide solo cuando está plano. Una posición se cierra por horizonte, stop-loss o take-profit, y la transición completa se entrega al cierre (formulación semi-Markov).
- Si el stop y el take-profit caen en la misma barra, se ejecuta primero el stop.
- Costo de 0.125% por lado, cobrado sobre el nocional de entrada y el de salida.
- Los estadísticos de normalización salen solo del entrenamiento de cada fold.

## Datos
El archivo de Canvas trae 75,588 filas (`auditar_datos()` en `code/data.py` reproduce estas cifras):
- 672 marcas Unix vienen en microsegundos (2025-02-12 a 2025-03-11) y se convierten a milisegundos.
- 43 marcas de febrero de 2018 caen a las hh:28 y se redondean hacia abajo a la hora; ninguna choca con otra barra.
- 506 filas repiten una fecha, todas con valores idénticos a su copia; se descartan y quedan 75,082 barras.
- Faltan 1,114 horas del calendario (987 en 2025 y 2026), en 376 huecos; el más largo es de 145 horas (desde 2025-07-16 00:00). Falta la barra de las 00:00 en 257 días de 2025 y en los 116 días de 2026.
- No se rellenan: la columna `hueco` las marca y las variables usan ventanas en horas de calendario, para que su significado sea el mismo en entrenamiento y en prueba.

## Pendiente
- Conectar en `main.py` `generar_eda()` y `generar_analisis_variables()` (ya generan `btcusdt_eda.pdf` y `feature_analysis_fold_k.csv`).
- Búsqueda de hiperparámetros en validación y segundo algoritmo.
- Datos del S&P 500: falta confirmar la fuente con el profesor; `indexar()` en `code/evaluate.py` ya construye el benchmark con la serie que se le pase.
- Evaluación en prueba (una sola vez), `trade_log_fold_k.csv`, `equity_curves_test_fold_k.png`, `training_curves_fold_k.png` y `metrics_summary.csv`.
- Sensibilidad a la resolución intrabarra y al retraso de una barra, y ablación de variables.
- Reporte, recorrido del código y presentación.

## Uso de asistencia de IA
El esqueleto inicial (estructura, entorno, contabilidad, pruebas y `main.py`) se generó con Claude Code y fue revisado por el equipo.

- Datos, análisis exploratorio, selección de variables y métricas (Gian): se usó Claude Code para escribir `code/eda.py`, `code/analisis_variables.py`, los cambios a `code/data.py` y `code/evaluate.py`, sus pruebas y los borradores de `docs/secciones/`. Las decisiones de diseño (ventanas de calendario, criterio de regímenes, piso de información mutua por desplazamientos circulares, selección con el train del fold 1) se discutieron y aprobaron antes de implementarse, y cada cifra de los borradores sale de un artefacto que genera el código.

PENDIENTE: completar esta sección al cierre con las partes de Ian y JP.
