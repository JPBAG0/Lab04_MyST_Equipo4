# Recorrido del código

Autor: Ian Carlo Escalante Martínez, con los módulos de cada integrante.

Este documento explica cómo está organizado el código, qué hace cada módulo, en qué orden se ejecuta y cuáles decisiones de implementación no son evidentes al leerlo. Las referencias son a funciones y archivos del repositorio.

## 1. Cómo se corre

| Comando | Qué hace |
|---|---|
| `python main.py` | Pipeline completo: datos, análisis exploratorio, análisis de variables, líneas base, entrenamiento por fold y semilla y validación |
| `python main.py --prueba` | Además evalúa el conjunto de prueba, una sola vez, con todo congelado |
| `python main.py --rapido` | Un fold, una semilla y 2,000 pasos, para comprobar que todo conecta |
| `python code/experimentos.py` | Experimentos de diseño del entorno: estadísticas de la posición con train y variantes entrenadas y evaluadas en validación |
| `python -m pytest -q tests` | Pruebas: las cuatro obligatorias más las de variables, métricas, EDA, contribución y creencia |
| `python docs/construir_pdf.py` | Arma `docs/reporte.pdf` y `docs/walkthrough.pdf` desde `docs/secciones/*.md` |
| `python docs/figuras_presentacion.py` y `python docs/construir_presentacion.py` | Figuras de la presentación (`docs/figuras/`) y `docs/presentacion.pdf`, impreso con Edge o Chrome |

Las semillas se fijan en `data.SEED = 42`; las corridas usan 42, 43 y 44. Las versiones de Stable-Baselines3, Gymnasium y PyTorch están fijadas en `requirements.txt` y se guardan en el `.json` de metadatos de cada modelo (`train.versiones`).

## 2. Estructura

| Archivo | Responsabilidad |
|---|---|
| `code/data.py` | Lectura y auditoría del CSV, limpieza, variables causales, folds walk-forward, normalización por fold y carga del S&P 500 (solo benchmark) |
| `code/eda.py` | Análisis exploratorio con datos de entrenamiento: regímenes, distribución de retornos, autocorrelación y estacionariedad (`btcusdt_eda.pdf`) |
| `code/analisis_variables.py` | Información mutua, correlaciones, persistencia y estacionariedad de cada variable por fold (`feature_analysis_fold_k.csv`) y la regla de selección del estado |
| `code/creencia.py` | Componente de creencia del estado: volatilidad bayesiana con su incertidumbre |
| `code/env.py` | Entorno Gymnasium semi-Markov: decisión, simulación de la posición, cierre y observación |
| `code/reward.py` | Contabilidad de una operación y funciones de contribución |
| `code/train.py` | Entrenamiento con SB3 por fold y semilla, con metadatos |
| `code/evaluate.py` | Recorrido de políticas, líneas base, curva de capital, métricas y benchmarks |
| `code/experimentos.py` | Comparación de decisiones de diseño (contribución, creencia, cortos, episodio, horizonte) y ablación por familia de variables |
| `code/analisis_prueba.py` | Análisis de la prueba con los agentes congelados: sensibilidad, peores operaciones con su estado y periodo de mayor drawdown |
| `code/plots.py` | Figuras de entrenamiento y de capital |
| `main.py` | Punto de entrada único |

`code/` no es un paquete (no lleva `__init__.py`) porque su nombre choca con el módulo `code` de la biblioteca estándar. `main.py`, `tests/conftest.py` y los scripts agregan esa carpeta a la ruta de importación.

## 3. Flujo de datos

1. `cargar_precios()` lee el CSV de Canvas. Convierte las 672 marcas Unix que vienen en microsegundos, redondea las 43 marcas fuera de la hora, descarta las 506 filas repetidas (idénticas a su copia) y no rellena las 1,114 horas faltantes. La columna `hueco` marca las barras que llegan después de un salto.
2. `calcular_variables()` calcula las 17 candidatas con ventanas de horas de calendario (`rolling("168h")`), no de filas, y la volatilidad usa solo retornos entre barras separadas exactamente por una hora. `calcular_features()` se queda con las 12 de `VARIABLES_ESTADO`.
3. `preparar_fold()` recorta train, validación y prueba con las fechas de `FOLDS`, ajusta el `Normalizador` (media y desviación) solo con el train y lo aplica congelado a los tres tramos, con recorte en ±10 desviaciones. Con `con_creencia=True` agrega las dos variables de `creencia.py` antes de normalizar.
4. `TradingEnv` recibe los precios y las observaciones de un tramo, alineados fila a fila.
5. `train.entrenar()` envuelve el entorno del train en `Monitor`, entrena DQN o PPO y guarda modelo, monitor y metadatos en `artifacts/modelos/`.
6. `evaluate.evaluar()` recorre el tramo completo con la política determinista, reconstruye la curva de capital hora por hora (`curva_horaria`) y calcula las métricas.

## 4. El entorno (`env.py`)

`step(accion)` tiene dos ramas:

- Esperar (acción 0, o acción 2 si no se permiten cortos): avanza una fila y suma una hora plana.
- Abrir (1 o 2): `_simular_operacion` abre en la apertura de la barra siguiente y recorre las barras hasta el primer evento de cierre. Regresa una sola transición con la contribución de toda la operación y deja el índice actual en la barra de salida.

Decisiones no evidentes:

- La decisión en t usa la barra t completa y se ejecuta en la apertura de t+1. Por eso el ciclo de `_simular_operacion` empieza en `t + 1` y la apertura de la barra de entrada nunca dispara stop ni take-profit (`i > i_entrada`).
- Orden de revisión dentro de una barra: primero la apertura (si abre más allá del stop o del take-profit, se llena en la apertura, que es peor que el nivel), luego el extremo adverso y al final el favorable. Si los dos extremos tocan en la misma barra, se marca `ambigua` y gana el stop mientras `stop_primero = True`.
- El horizonte se busca con `np.searchsorted` sobre las horas transcurridas (`self._horas`), no sumando 24 filas. Si el tramo se acaba antes, la razón de salida es `fin_datos`.
- `peor_capital` (`_peor_capital`) es el mínimo del capital valuado a mercado con el extremo adverso de cada barra, incluido el costo de entrada. En la barra de salida por stop el extremo es el precio de llenado, para no contar como pérdida un mínimo que la orden ya había cortado. Lo usa la contribución con drawdown.
- La observación son las variables de mercado de la fila actual más tres físicas: log del capital relativo, drawdown actual y horas planas entre 24. No incluye posición ni precio de entrada porque en las épocas de decisión el agente siempre está plano.
- `terminated` es la ruina (capital en la mitad del inicial) y `truncated` es el fin de la ventana. Son distintos a propósito: SB3 hace bootstrap en la truncación y no en la ruina. En validación y prueba se usa `fraccion_ruina = 0` para recorrer el año completo.
- `reset` elige un inicio aleatorio con `self.np_random` cuando hay `largo_episodio` (entrenamiento) y empieza en la primera fila cuando no (evaluación).

## 5. Contribución y contabilidad (`reward.py`)

- `pnl_operacion` es la única fórmula de P&L del proyecto: la usan el entorno y el benchmark de comprar y mantener. Unidades = nocional / precio de entrada; costos = 0.125% sobre el nocional de entrada más 0.125% sobre el de salida.
- Todas las contribuciones reciben un `Transicion` (capital antes y después, peor capital y pico previo) para que el entorno no tenga que saber qué usa cada una. `contribucion(nombre, t, peso)` despacha y solo la de drawdown usa el peso.
- `drawdown_agregado` mide contra el pico histórico de la cuenta, no contra el capital de entrada: una pérdida dentro de un drawdown que ya existía solo se castiga por lo que lo profundiza.

## 6. Creencia (`creencia.py`)

`filtrar` es una recursión de una pasada con `alfa` y `beta`. Antes de cada barra los dos se multiplican por δ elevado a las horas transcurridas, y solo se agrega el retorno si la barra anterior está a una hora exacta. Por eso un hueco del archivo baja α (más incertidumbre) en lugar de producir un retorno falso de varias horas. El piso α ≥ 2 garantiza que la varianza a posteriori exista. `elegir_delta` es la única función que mira el siguiente retorno, y solo con precios de entrenamiento.

## 7. Evaluación y métricas (`evaluate.py`)

- `curva_horaria` valúa a mercado las posiciones abiertas al cierre de cada barra. Con eso el Sharpe y el drawdown se calculan sobre la misma rejilla horaria para el agente y para los benchmarks.
- `comprar_y_mantener` es una sola operación larga con la misma contabilidad y la misma convención de ejecución que el agente (compra en la apertura de la segunda barra).
- La anualización usa años de calendario y no número de filas, por los huecos.
- `relacion_con_btc` y `exceso_sobre` responden la sección 3.9.3 (correlación y beta con BTC) y el alfa sobre cada benchmark.

## 8. Experimentos de diseño (`experimentos.py`)

- `operar_en_cada_barra` es una versión vectorizada de `_simular_operacion` (abre en cada barra y aplica las mismas reglas de llenado). Sirve para recorrer la rejilla de horizonte, stop y take-profit sobre todo el train en segundos. `test_simulacion_vectorizada_igual_al_entorno` (en `tests/test_datos_reales.py`) la compara contra el entorno en 210 operaciones largas y 210 cortas de 2019, sin ninguna diferencia en razón de salida, duración ni P&L neto.
- `VARIANTES` cambia una sola decisión respecto de la base; `correr_variante` entrena y evalúa una variante en un fold y una semilla, y `comparar_en_validacion` las reparte en procesos paralelos. Nada de esto toca la prueba.

## 8b. Selección, prueba y análisis de la prueba (`main.py` y `analisis_prueba.py`)

- `correr_fold` entrena DQN y PPO con las tres semillas, evalúa todo en validación y elige para la prueba la semilla de DQN con mayor retorno total en validación. PPO se evalúa igual pero no compite en la selección.
- `evaluar_tramo` usa `fraccion_ruina = 0` y agrega a cada política su correlación y beta con BTC y su alfa sobre comprar y mantener, que tiene su propia bitácora con la misma contabilidad.
- `validation_results_fold_k.csv` junta la corrida final (`origen = corrida_final`) con la búsqueda de diseño de ese fold (`origen = busqueda_de_diseno`, de `variantes_validacion.csv`).
- `agregar_entre_folds` escribe en `metrics_summary.csv` las filas por fold, la política `agente_elegido` (que puede ser otra semilla en cada fold) y la media y la desviación estándar entre folds.
- `analizar_prueba` recarga los modelos guardados y vuelve a recorrer la prueba sin elegir nada: con el supuesto contrario en la barra ambigua (`stop_primero = False`), con datos atrasados una barra (`con_retraso`: en t ve las variables de t−1 y sigue llenando en la apertura de t+1), las tres peores operaciones con el estado en la barra de la decisión (`estado_a_la_entrada`) y el periodo de mayor drawdown con su figura.
- La ablación (`quitar_familia` en `experimentos.py`) quita de las observaciones ya normalizadas las columnas de una familia; el normalizador no cambia.

## 9. Pruebas

| Archivo | Qué garantiza |
|---|---|
| `tests/test_env.py` | Las cuatro obligatorias: `check_env` sin advertencias, causalidad de la observación, operación de referencia a mano (take-profit en la segunda barra, P&L neto de 374.50) e identidad contable |
| `tests/test_variables.py` | Causalidad de las 17 candidatas con huecos y ventanas en horas de calendario |
| `tests/test_metricas.py` | Comprar y mantener, métricas, anualización con huecos, benchmark del S&P 500 sin cierres futuros, correlación y alfa, todos a mano |
| `tests/test_datos_reales.py` | Las obligatorias sobre el BTCUSDT real (causalidad en el fin del train y alrededor del hueco de 145 horas de 2025, `check_env` en la validación de 2025, identidad contable) y la identidad contable de los cuatro `trade_log` entregados contra `metrics_summary.csv` |
| `tests/test_analisis_variables.py` | El objetivo del análisis de variables no usa precios posteriores al train |
| `tests/test_eda.py` | Fechado de ciclos y conclusiones de estacionariedad |
| `tests/test_contribucion.py` | Drawdown de la operación de referencia a mano, drawdown que solo cuenta lo que profundiza, horizonte en horas con un hueco y causalidad de la creencia |

## 10. Supuestos que el código hace y la realidad no

El simulador supone que el resto del sistema es gratuito, instantáneo y perfecto: llena todo el capital al precio de apertura o exactamente al nivel del stop, sin impacto de mercado ni deslizamiento, sin latencia y con datos completos y a tiempo. Su magnitud se estima en la sección de fallas de producción del reporte.
