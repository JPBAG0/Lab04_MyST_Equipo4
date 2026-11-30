# Lab 04 — Agente de Reinforcement Learning para BTCUSDT

Microestructura y Sistemas de Trading, ITESO, Otoño 2026. Equipo 4.

**Estado (29-nov-2026): entrega final.** Pipeline completo, prueba evaluada una sola vez con todo congelado, reporte, recorrido del código y presentación en `docs/`.

## Integrantes
| Integrante | GitHub | Responsabilidad |
|---|---|---|
| Juan Pablo Barba González | JPBAG0 | Esqueleto, entorno base, entrenamiento por fold y semilla, `main.py`, evaluación en prueba, análisis de operaciones y sensibilidad, ablación, presentación |
| Gian Carlo Campos Sayavedra | GCCS11 | Auditoría de datos, variables causales, análisis exploratorio, selección de variables, métricas y benchmarks |
| Ian Carlo Escalante Martínez | ianmartinez01 | Formulación de Powell, componente de creencia, contribución, parámetros del entorno, experimentos de diseño, reporte y recorrido del código |

## Nivel de alcance
Completo: todos los entregables de las secciones 2 a 4 del enunciado. Dos decisiones declaradas:
- El benchmark del S&P 500 (sección 3.7) usa la serie diaria `SP500` de FRED, en `data/SP500_FRED.csv`. Es la única fuente externa y solo sirve para comparar: no entra al estado ni a la recompensa del agente, que usan solo el archivo de Canvas (3.1). Sus filas se agregaron a los artefactos de la corrida final sin reentrenar, porque no dependen del agente (detalle en la sección de resultados del reporte); `main.py --prueba` ya las genera.
- No hay acción de cierre explícita (el cuarto evento de la sección 3.3 es opcional); la posición se cierra por horizonte, stop o take-profit. La razón está en la formulación del reporte.

## Instalación
Python 3.12. Desde la carpeta del repositorio:

```
python -m venv .venv
.venv\Scripts\activate          # en macOS o Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducción
Comando exacto que produce todos los artefactos exigidos (semillas 42, 43 y 44 fijas):
```
python main.py --prueba
```

Hace, en orden: auditoría y análisis exploratorio (`btcusdt_eda.pdf`), análisis de variables por fold (`feature_analysis_fold_k.csv`), `check_env` y líneas base, entrenamiento de DQN y PPO con 3 semillas por fold (`training_curves_fold_k.png`), validación (`validation_results_fold_k.csv`), una sola evaluación en prueba (`trade_log_fold_k.csv`, `equity_curves_test_fold_k.png`, `metrics_summary.csv` con media y desviación entre folds) y el análisis de la prueba con los agentes congelados (`sensibilidad_prueba.csv`, `peores_operaciones.csv`, `mayor_drawdown.csv` y `mayor_drawdown_test.png`). En una PC de 12 núcleos tarda unos 40 minutos (20 de ellos en el análisis de variables). El agente que va a prueba en cada fold es la semilla de DQN con mayor retorno en validación; PPO se reporta como segundo algoritmo.

Reproducibilidad: en la misma máquina, dos corridas con las mismas semillas dan exactamente las mismas cifras. Entre máquinas distintas no: PyTorch en CPU cambia el orden de las sumas según el procesador y el número de hilos, y el entrenamiento diverge. Por ejemplo, la validación del fold 1 con λ = 2 da −62%, −7% y −47% (semillas 42, 43 y 44) en la máquina donde se corrieron los experimentos de diseño y −69%, +8% y −51% en la que corrió la versión final. La diferencia es del mismo tamaño que la dispersión entre semillas, que es la incertidumbre que reportamos.

Metadatos de cada corrida: cada entrenamiento escribe `artifacts/modelos/<algoritmo>_fold<k>_semilla<s>.json` con las versiones de Stable-Baselines3, Gymnasium, PyTorch y NumPy (`versiones()` en `code/train.py`), los pasos, los hiperparámetros y los parámetros del entorno.

Otros comandos:
- `python main.py` hace lo mismo sin tocar la prueba.
- `python main.py --rapido` corre un fold, una semilla y 2,000 pasos para comprobar que todo conecta.
- `python -m pytest -q tests` corre las pruebas.
- `python code/experimentos.py` corre los experimentos de diseño en validación (contribución, creencia, cortos, episodio, horizonte y la ablación por familia de variables) y escribe `variantes_*.csv`, `parametros_train.csv` y `creencia_delta.csv`.
- `python docs/construir_pdf.py` arma `docs/reporte.pdf` y `docs/walkthrough.pdf`; `python docs/figuras_presentacion.py` y `python docs/construir_presentacion.py` arman `docs/presentacion.pdf` (necesita Edge o Chrome para imprimir el PDF).

## Estructura
```
Lab04_MyST_Equipo4/
├── main.py            punto de entrada único
├── code/
│   ├── data.py               carga, auditoría, variables causales, folds y normalización por fold
│   ├── eda.py                análisis exploratorio (btcusdt_eda.pdf)
│   ├── analisis_variables.py información mutua, correlaciones y selección del estado
│   ├── creencia.py           componente de creencia: volatilidad bayesiana con su incertidumbre
│   ├── env.py                entorno Gymnasium semi-Markov
│   ├── reward.py             contabilidad de la operación y funciones de contribución
│   ├── train.py              entrenamiento SB3 por fold y semilla, con metadatos
│   ├── evaluate.py           líneas base, curva de capital, métricas y benchmarks
│   ├── experimentos.py       variantes de diseño y ablación en validación
│   ├── analisis_prueba.py    sensibilidad, peores operaciones y mayor drawdown en prueba
│   └── plots.py              figuras
├── data/              Binance_BTCUSDT_1h.csv, tal como está en Canvas, y SP500_FRED.csv (solo benchmark)
├── artifacts/         artefactos que genera main.py (los pesos de los modelos entrenados no se suben)
├── tests/             las cuatro pruebas obligatorias (con datos sintéticos y con el BTCUSDT real) y las de variables, métricas, EDA y contribución
└── docs/              reporte.pdf, walkthrough.pdf, presentacion.pdf, secciones/ y scripts que los arman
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

## Uso de asistencia de IA
El esqueleto inicial (estructura, entorno, contabilidad, pruebas y `main.py`) se generó con Claude Code y fue revisado por el equipo.

- Datos, análisis exploratorio, selección de variables y métricas (Gian): se usó Claude Code para escribir `code/eda.py`, `code/analisis_variables.py`, los cambios a `code/data.py` y `code/evaluate.py`, sus pruebas y los borradores de `docs/secciones/`. Las decisiones de diseño (ventanas de calendario, criterio de regímenes, piso de información mutua por desplazamientos circulares, selección con el train del fold 1) se discutieron y aprobaron antes de implementarse, y cada cifra de los borradores sale de un artefacto que genera el código.

- Entrenamiento, evaluación y análisis de la prueba (JP): se usó Claude Code para escribir la versión final de `main.py` (dos algoritmos, agregación entre folds, evaluación sin corte por ruina), `code/analisis_prueba.py`, la ablación en `code/experimentos.py`, las anotaciones de `code/plots.py`, los scripts de la presentación y los borradores de `docs/secciones/resumen.md`, `resultados.md`, `fallas_produccion.md` y `preguntas.md`; cada cifra de esos textos sale de un artefacto de la corrida final y se revisó contra él. Las reglas que afectan la validez (la prueba se toca una sola vez, el agente se elige solo con validación, la ablación no cambia el estado elegido) se fijaron antes de correr la prueba.

- Formulación, contribución y parámetros (Ian): se usó Claude Code para escribir `code/creencia.py`, la contribución con drawdown en `code/reward.py`, los cambios a `code/env.py` (horizonte en horas y peor capital de la operación), `code/experimentos.py`, `tests/test_contribucion.py`, `docs/construir_pdf.py` y los borradores de `docs/secciones/formulacion.md`, `contribucion.md`, `parametros.md` y `walkthrough.md`. La formulación se contrastó con la notación de las sesiones 11 y 12, δ de la creencia se eligió solo con el train, las variantes de diseño se compararon solo en validación con la regla de selección de λ escrita antes de ver la prueba, y la simulación vectorizada de la rejilla de parámetros se verificó contra el entorno operación por operación.
