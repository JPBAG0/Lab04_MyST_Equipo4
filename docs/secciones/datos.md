# Datos y análisis exploratorio

Autor: Gian Carlo Campos Sayavedra. Borrador para integrar en `docs/reporte.pdf`.

Todas las cifras de esta sección salen de `python main.py` (funciones `auditar_datos` en `code/data.py` y `generar_eda` en `code/eda.py`) y están en `artifacts/btcusdt_eda.pdf` y `artifacts/eda_*.csv`. El análisis exploratorio usa solo barras hasta 2024-12-31, el fin del entrenamiento del fold 4; la auditoría del archivo describe el CSV completo porque mide su calidad y no ajusta nada.

## 1. Fuente y convención temporal

El archivo de Canvas (`data/Binance_BTCUSDT_1h.csv`, de CryptoDataDownload) trae velas horarias OHLCV de BTCUSDT de 2017-08-17 04:00 a 2026-04-26 23:00 UTC. La marca de tiempo de cada vela es su **hora de apertura**.

El benchmark de indexar al S&P 500 (sección 3.7 del enunciado) usa una segunda fuente: la serie diaria `SP500` de FRED (Federal Reserve Bank of St. Louis), guardada sin modificar en `data/SP500_FRED.csv` y descargada el 2026-11-29. Solo sirve para comparar: no entra al estado ni a la recompensa del agente, que se construyen solo con el archivo de Canvas. `cargar_sp500` en `code/data.py` descarta los días sin cotización (feriados de EE. UU.) y fecha cada cierre a las 16:00 de Nueva York convertidas a UTC (20:00 en horario de verano y 21:00 en invierno). Así, cada hora del benchmark usa el último cierre ya publicado. Es el índice de precio, sin dividendos, así que el benchmark queda ligeramente por debajo de un fondo indexado real.

El simulador decide en t con la información hasta el cierre de la barra t y ejecuta en la **apertura de t+1**. Esa convención es razonable con estos datos: en barras consecutivas, la diferencia entre la apertura de t y el cierre de t-1 tiene una mediana de 1.6e-7 y un percentil 99 de 0.20%. La apertura de la barra siguiente es, en la práctica, el precio disponible al momento de decidir. Lo que no modela es el impacto de mercado ni la latencia (se discute en la sección de fallas de producción).

## 2. Auditoría y limpieza

El enunciado habla de 75,558 registros; el archivo trae 75,588 filas. La auditoría encontró lo siguiente:

| Problema | Cifra | Tratamiento en `cargar_precios()` |
|---|---|---|
| Marcas Unix en microsegundos (2025-02-12 a 2025-03-11) | 672 | se dividen entre 1,000 para pasarlas a milisegundos |
| Marcas fuera de la hora exacta (hh:28, febrero de 2018) | 43 | se redondean hacia abajo a la hora; ninguna choca con otra barra |
| Filas con fecha repetida | 506 | se descartan; las 506 tienen valores idénticos a su copia (0 con valores distintos) |
| Barras con OHLC incoherente (máximo menor que apertura o cierre, etc.) | 0 | ninguno |
| Barras con volumen cero | 4 | se conservan; `volumen_rel` suma 1 USDT para evitar log(0) |

Después de limpiar quedan **75,082 barras únicas** de las 76,196 horas del calendario: **faltan 1,114 horas en 376 huecos**. Faltan 7, 61, 28, 17 y 13 horas en 2017 a 2021, 1 en 2023, **687 en 2025 y 300 en 2026**. El hueco más largo dura 145 horas, desde 2025-07-16 00:00. De las horas faltantes, 374 son la barra de las 00:00: 257 en 2025 y 116 en 2026, es decir, todos los días del 1 de enero al 26 de abril de 2026. Es un defecto del archivo, no una pausa del mercado (BTC opera 24/7).

![Auditoría del archivo y horas faltantes por año](../../artifacts/eda_auditoria.png)

### Decisión: no rellenar huecos y medir las ventanas en horas de calendario

- **Elección.** Las horas faltantes no se rellenan. Las variables se calculan con ventanas de calendario (por ejemplo, la volatilidad de las últimas 168 horas y no de las últimas 168 filas), y la volatilidad usa solo retornos entre barras consecutivas, para que un salto sobre un hueco no cuente como un retorno de una hora.
- **Alternativa rechazada 1: ventanas por filas** (lo que hacía el esqueleto). Entre 2017 y 2024, una ventana de 24 filas abarca más de 24 horas solo entre 0.0% y 2.2% de las veces. En 2025 pasa en el **67.9%** de las barras y en 2026 en el **100%**. La consecuencia es un cambio de distribución entre entrenamiento y prueba que viene del archivo, no del mercado: medida por filas, `vol_168` sale **6.9% más alta** en 2026 y 1.9% más alta en 2025, mientras que entre 2017 y 2024 el sesgo es como máximo de 0.3%.
- **Alternativa rechazada 2: rellenar con el último precio.** Inventaría barras planas sin volumen en las que el entorno podría abrir o cerrar posiciones a precios que nunca existieron, y deprimiría artificialmente la volatilidad.
- **Lo que se pierde.** Después de un hueco largo, una ventana no alcanza la mitad mínima de observaciones que exige cada estimador, y esas barras quedan sin observación válida. Son 7, 33 y 14 barras en 2017 a 2019, y **263 en 2025 y 89 en 2026**, que `preparar_fold` descarta. Por la misma razón, el horizonte de la posición en `env.py` se mide en horas de calendario desde la apertura y no en filas.

| Año | Barras | Ventanas de 24 filas > 24 h | Ventanas de 168 filas > 168 h | Sesgo de vol_168 por filas | Barras sin observación |
|---|---|---|---|---|---|
| 2017 | 3277 | 0.7% | 5.1% | +0.1% | 7 |
| 2018 | 8699 | 1.9% | 11.7% | +0.3% | 33 |
| 2019 | 8732 | 1.4% | 9.6% | +0.0% | 14 |
| 2020 | 8767 | 2.2% | 14.3% | -0.0% | 0 |
| 2021 | 8747 | 1.6% | 11.0% | +0.0% | 0 |
| 2022 | 8760 | 0.0% | 0.0% | +0.0% | 0 |
| 2023 | 8759 | 0.3% | 1.9% | -0.0% | 0 |
| 2024 | 8784 | 0.0% | 0.0% | +0.0% | 0 |
| 2025 | 8073 | 67.9% | 67.9% | +1.9% | 263 |
| 2026 | 2484 | 100.0% | 100.0% | +6.9% | 89 |

La causalidad con huecos está probada en `tests/test_variables.py`: las 17 variables candidatas calculadas con datos hasta la fila i coinciden con las calculadas sobre la serie completa, en una serie sintética con el mismo patrón de huecos que el archivo.

## 3. Regímenes de mercado (pregunta 1)

**Criterio.** Fechado de ciclos tipo Bry-Boschan / Pagan-Sossounov sobre el cierre diario de 2017-08-17 a 2024-12-31:

1. Un pico (valle) es el máximo (mínimo) de los 90 días anteriores y posteriores.
2. Picos y valles se alternan; entre dos picos seguidos se conserva el más alto (y entre dos valles, el más bajo).
3. Una fase debe mover el precio al menos 20% y durar al menos 60 días; si no, sus puntos de giro se eliminan.

**Robustez.** Con ventana de 90 o 120 días, las 12 combinaciones de amplitud mínima (20% o 30%) y duración mínima (30, 60 o 90 días) producen **exactamente los mismos 11 regímenes** (`eda_sensibilidad_regimenes.csv`). Con una ventana de 60 días salen entre 9 y 17, porque los rebotes de algunas semanas empiezan a contar como regímenes.

**Alternativa rechazada: ventana de 60 días.** Con amplitud de 20% y fase mínima de 60 días produce 15 regímenes en lugar de 11. Los cuatro puntos de giro extra son un rebote de 2022-01-22 a 2022-03-29 (de 35,071 a 47,435 USDT) dentro del bajista de 2022 y una corrección de 2023-04-14 a 2023-09-11 (de 30,467 a 25,163 USDT) dentro del alcista de 2023. Son movimientos de dos a cinco meses dentro de una tendencia que los contiene, no cambios de régimen. Con 90 días el resultado deja de depender de los otros dos parámetros, y por eso se eligió esa ventana.

**Advertencia.** El fechado usa una ventana centrada, es decir, mira hacia adelante. Los regímenes son descriptivos y **no entran al estado del agente**.

| Régimen | Tipo | Inicio | Fin | Días | Retorno | Vol. anual | Drawdown máx. | Primer fold que lo entrena |
|---|---|---|---|---|---|---|---|---|
| R1 | alcista | 2017-08-17 | 2017-12-16 | 121 | +343.3% | 129.7% | -40.8% | 1 |
| R2 | bajista | 2017-12-16 | 2018-12-15 | 364 | -81.7% | 106.4% | -83.9% | 1 |
| R3 | alcista | 2018-12-15 | 2019-06-26 | 193 | +303.7% | 62.9% | -19.4% | 1 |
| R4 | bajista | 2019-06-26 | 2020-03-12 | 260 | -59.8% | 76.5% | -65.6% | 1 |
| R5 | alcista | 2020-03-12 | 2021-04-13 | 397 | +703.4% | 85.9% | -47.8% | 1 |
| R6 | bajista | 2021-04-13 | 2021-07-20 | 98 | -50.7% | 98.4% | -54.7% | 1 |
| R7 | alcista | 2021-07-20 | 2021-11-08 | 111 | +119.2% | 66.0% | -23.1% | 1 |
| R8 | bajista | 2021-11-08 | 2022-11-21 | 378 | -75.7% | 66.3% | -77.2% | 2 |
| R9 | alcista | 2022-11-21 | 2024-03-13 | 478 | +349.2% | 43.4% | -21.7% | 4 |
| R10 | bajista | 2024-03-13 | 2024-09-06 | 177 | -24.4% | 54.8% | -32.3% | 4 |
| R11 | alcista | 2024-09-06 | 2024-12-31 | 116 | +66.6% | 49.2% | -15.1% | 4 |

Retorno y drawdown se miden sobre cierres horarios dentro de la fase. La volatilidad es la desviación del retorno horario multiplicada por la raíz de 8,760.

![Precio y drawdown con regímenes](../../artifacts/eda_regimenes.png)

**Lectura.**

- **Cuatro tipos de régimen claramente distintos:**
  - alcistas de volatilidad extrema (R1: +343%, volatilidad de 129.7%);
  - bajistas profundos y largos (R2 y R8: caídas de 81.7% y 75.7%, drawdowns de 83.9% y 77.2%, casi un año cada uno);
  - colapsos rápidos (R6: -50.7% en 98 días, con 98.4% de volatilidad);
  - alcistas de baja volatilidad (R9: +349% en 478 días con solo 43.4% de volatilidad y drawdown máximo de 21.7%).
- **La volatilidad cae de régimen a régimen.** Pasa de más de 100% en 2017 y 2018 a entre 43% y 55% en 2023 y 2024 (ver también la figura de volatilidad móvil abajo).
- **Consecuencia para el walk-forward.** El fold 1 entrena con R1 a R7 (volatilidades de 62.9% a 129.7%) y se prueba en 2023, dentro de R9 (43.4%). Es decir, **el fold 1 se evalúa en un régimen de volatilidad que nunca vio**. R8 (el bajista de 2022) entra al entrenamiento hasta el fold 2, y R9 a R11 solo al del fold 4. Esto es un candidato natural a explicar diferencias de desempeño entre folds (pregunta 4).

## 4. Distribución de retornos

| Estadístico (train 2017-08 a 2024-12) | Horario | Diario |
|---|---|---|
| Observaciones | 64,496 | 2,693 |
| Media | 0.0047% | 0.11% |
| Desviación estándar | 0.82% | 3.77% |
| Asimetría | -0.47 | -0.97 |
| Curtosis en exceso (normal = 0) | 34.0 | 14.8 |
| Jarque-Bera | 3.12e6 (p < 1e-300) | 2.51e4 (p < 1e-300) |
| Fracción de retornos a más de 4 desviaciones | 0.947% | 0.446% |
| La misma fracción bajo una normal | 0.0063% | 0.0063% |
| Mínimo / máximo | -20.1% / +16.0% | -50.3% / +20.3% |

Los retornos horarios a más de 4 desviaciones son **unas 150 veces más frecuentes** que bajo una normal, y la asimetría es negativa (las caídas extremas son más grandes que las subidas). Implicaciones para el diseño:

- Un stop-loss se puede brincar: una barra de -20% abre muy por debajo del stop. El entorno lo maneja llenando en la apertura cuando la barra abre más allá del stop.
- Cualquier medida de riesgo basada en la normal subestima las colas. Por eso las métricas incluyen drawdown máximo y Sortino, no solo Sharpe.
- La normalización con media y desviación estándar se recorta a ±10 desviaciones (`LIMITE_Z` en `data.py`), porque con esta curtosis hay observaciones extremas.

![Densidad y QQ contra la normal](../../artifacts/eda_distribucion.png)

## 5. Autocorrelación y agrupamiento de volatilidad

- **Retornos r.** La ACF en el rezago 1 es **-0.045**, contra una banda de ±0.0077 bajo ruido blanco. Es significativa por el tamaño de la muestra, pero económicamente pequeña: una reversión de corto plazo compatible con el rebote entre compra y venta. En el rezago 24 es -0.043. Ljung-Box rechaza la ausencia de autocorrelación (Q(24) = 415, Q(168) = 884, p < 1e-72), pero el valor absoluto de cada coeficiente es menor a 0.05.
- **Retornos absolutos |r|.** La ACF es **0.31** en el rezago 1 y sigue en **0.14 a las 168 horas**, con decaimiento lento. r² muestra lo mismo (0.18 en el rezago 1). Ljung-Box: Q(24) = 87,839 para |r|.
- **Conclusión.** El signo del retorno casi no tiene memoria; su **magnitud sí la tiene, y mucha**. Esto es lo que justifica incluir varias medidas de volatilidad en el estado y no muchos rezagos del retorno (detalles en la sección de selección de variables).

![ACF de r, |r| y r²](../../artifacts/eda_autocorrelacion.png)

## 6. Estacionariedad (pregunta 2)

ADF (H0: raíz unitaria) y KPSS (H0: estacionaria en nivel) sobre el entrenamiento de cada fold. Conclusión al 5%: estacionaria si ADF rechaza y KPSS no; no estacionaria si al revés; ambigua en otro caso.

| Fold | Serie | ADF estad. | ADF p | KPSS estad. | KPSS p | Conclusión |
|---|---|---|---|---|---|---|
| 1 | precio | -0.56 | 0.881 | 20.305 | <0.01 | no estacionaria |
| 1 | log_precio | -0.74 | 0.837 | 21.943 | <0.01 | no estacionaria |
| 1 | retorno_horario | -27.43 | <0.001 | 0.107 | >0.10 | estacionaria |
| 2 | precio | -1.42 | 0.573 | 20.894 | <0.01 | no estacionaria |
| 2 | log_precio | -1.57 | 0.499 | 25.854 | <0.01 | no estacionaria |
| 2 | retorno_horario | -30.31 | <0.001 | 0.180 | >0.10 | estacionaria |
| 3 | precio | -1.32 | 0.622 | 19.871 | <0.01 | no estacionaria |
| 3 | log_precio | -1.40 | 0.584 | 26.609 | <0.01 | no estacionaria |
| 3 | retorno_horario | -32.91 | <0.001 | 0.084 | >0.10 | estacionaria |
| 4 | precio | 0.19 | 0.972 | 25.823 | <0.01 | no estacionaria |
| 4 | log_precio | -0.99 | 0.755 | 31.968 | <0.01 | no estacionaria |
| 4 | retorno_horario | -35.36 | <0.001 | 0.073 | >0.10 | estacionaria |

Statsmodels solo tabula el p-valor de KPSS entre 0.01 y 0.10; fuera de ese rango se reporta como desigualdad.

El resultado es el mismo en los cuatro folds: **precio y log-precio son no estacionarios, el retorno horario es estacionario**. Por eso el estado no contiene el precio en niveles: su media y su varianza cambian con el tiempo, y un normalizador ajustado con el entrenamiento quedaría fuera de rango en la prueba (el precio de 2024 está muy por encima de cualquier valor de 2017 a 2021). Todas las variables del estado son retornos, razones o logaritmos de razones.

## 7. Estacionalidad intradía

El retorno absoluto medio varía por hora UTC: el máximo es a las 14:00 (0.598%) y el mínimo a las 05:00 (0.392%), una razón de 1.53. Coincide con la apertura de los mercados de EE. UU. Esta estacionalidad existe, pero en la selección de variables `hora_sen` y `hora_cos` no superan el piso de información mutua contra el retorno futuro a 1 ni a 24 horas, y quedan fuera del estado.

![Volatilidad móvil de 30 días y estacionalidad intradía](../../artifacts/eda_volatilidad.png)

## 8. Limitaciones de esta sección

- Los regímenes son una descripción ex post con ventana centrada. No son una variable que el agente pueda observar en tiempo real.
- Las pruebas ADF y KPSS con 38 mil a 65 mil observaciones tienen potencia muy alta: KPSS rechaza estacionariedad ante desviaciones pequeñas. Por eso se reportan ambas pruebas y la conclusión conjunta, no una sola.
- La auditoría verifica la consistencia interna del archivo. No se contrasta contra otra fuente de precios de BTC porque el enunciado fija el archivo de Canvas como la fuente de datos del activo.
