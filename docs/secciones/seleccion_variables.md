# Selección de variables del estado de información

Autor: Gian Carlo Campos Sayavedra. Borrador para integrar en `docs/reporte.pdf` (responde la pregunta 2 de la sección 4 junto con la sección de datos).

Todas las cifras salen de `generar_analisis_variables` en `code/analisis_variables.py` y están en `artifacts/feature_analysis_fold_{1,2,3,4}.csv`, `artifacts/feature_selection.csv` y `artifacts/feature_selection_por_fold.csv`. Las variables se calculan en `calcular_variables` de `code/data.py`.

## 1. Qué se pregunta

Para cada variable candidata x(t), ¿contiene información sobre lo que pasará después de la decisión? Se usan tres objetivos, todos calculados **solo con el entrenamiento del fold**:

| Objetivo | Definición | Por qué |
|---|---|---|
| `ret_fut_1` | log(cierre en t+1 h / cierre en t) | señal de muy corto plazo |
| `ret_fut_24` | log(cierre en t+24 h / cierre en t) | 24 barras es el horizonte máximo de una posición en el entorno |
| `abs_ret_fut_24` | valor absoluto de `ret_fut_24` | magnitud del movimiento: decide si se toca el stop (2%) o el take-profit (4%) |

**Sin fuga.** El objetivo se calcula sobre los precios ya recortados al fin del entrenamiento, y solo si existe la barra exacta t + h. Las últimas 24 filas de cada train quedan en NaN y se descartan, así que ningún precio de validación o prueba entra al análisis. La última fila usada es 2021-12-30 23:00 en el fold 1 y 2024-12-30 23:00 en el fold 4, y se analizan 37,833, 46,593, 55,350 y 64,134 filas en los folds 1 a 4. Lo verifica `tests/test_analisis_variables.py`.

## 2. Candidatas

Diecisiete variables en cinco familias. Todas son causales (ventanas hacia atrás medidas en horas de calendario, ver la sección de datos) y lo prueba `tests/test_variables.py`.

| Familia | Variable | Definición en t |
|---|---|---|
| retorno | `ret_1`, `ret_4`, `ret_24`, `ret_72`, `ret_168` | log(cierre / último cierre conocido h horas antes) |
| volatilidad | `vol_24`, `vol_168` | desviación estándar de retornos horarios consecutivos en las últimas 24 o 168 h |
| volatilidad | `rango` | log(máximo / mínimo) de la barra t |
| volatilidad | `parkinson_24` | volatilidad de Parkinson: raíz de la media de log(H/L)² entre 4 ln 2, últimas 24 h |
| volatilidad | `ratio_vol` | log(vol_24 / vol_168): si la volatilidad reciente está por encima o por debajo de la semanal |
| tendencia | `tendencia_168` | log(cierre / media del cierre de las últimas 168 h) |
| tendencia | `dist_max_168` | log(cierre / máximo de las últimas 168 h): distancia al máximo semanal |
| tendencia | `rsi_14` | RSI de Cutler de 14 h (promedios simples de ganancias y pérdidas), centrado en 0 |
| actividad | `volumen_rel` | log(volumen / volumen medio de las últimas 168 h) |
| actividad | `operaciones_rel` | log(número de operaciones / su media de 168 h) |
| calendario | `hora_sen`, `hora_cos` | seno y coseno de 2π · hora / 24 |

No se considera el precio en niveles: es no estacionario en los cuatro folds (ADF con p ≥ 0.499 y KPSS con p < 0.01, sección de datos).

## 3. Medidas por variable (un CSV por fold)

- **Persistencia:** ACF en los rezagos 1, 24 y 168.
- **Estacionariedad:** ADF y KPSS, con la misma regla conjunta de la sección de datos.
- **Relación con cada objetivo:** Pearson, Spearman e información mutua (estimador kNN de Kraskov, k = 3, semilla fija).
- **Piso de significancia** para Spearman y para la información mutua: percentil 95 de la misma medida cuando el objetivo se desplaza circularmente 50 veces, al azar, entre 30 días y n - 30 días.
- **Redundancia:** la otra variable con mayor |Spearman|.

**Por qué desplazamientos circulares y no una permutación simple.** Las variables y el objetivo a 24 h están muy autocorrelacionados (la ACF en el rezago 1 de `vol_168` es 0.999 y `ret_fut_24` se traslapa 23 de 24 horas con el de la hora siguiente). Con datos dependientes, el estimador kNN de información mutua se sesga hacia arriba. Una permutación simple destruye la autocorrelación del objetivo, así que su piso no incluye ese sesgo y saldría demasiado bajo, lo que haría parecer informativa casi cualquier variable persistente. El desplazamiento circular conserva la autocorrelación de ambas series y solo rompe su alineación en el tiempo. El precio de esta elección es que el piso es más exigente.

## 4. Regla de selección

1. **Relevancia:** la información mutua supera su piso (MI / piso > 1) en al menos uno de los tres objetivos.
2. **Redundancia:** en orden descendente de MI / piso promedio, se acepta una variable relevante solo si su |Spearman| con cada variable ya aceptada es menor a 0.85.

**Con qué datos.** La regla se aplica **solo con el entrenamiento del fold 1** (2017-08 a 2021-12), que está contenido en el de los cuatro folds. Así, la selección no usa datos de validación ni de prueba de ningún fold.

**Alternativa rechazada: los cuatro folds juntos.** El entrenamiento del fold 4 llega a 2024-12 e incluye 2022 y 2023, que son la validación y la prueba del fold 1. Elegir el estado con él filtraría información del periodo de prueba del fold 1 a su modelo. Con los cuatro folds juntos, la regla elegía `tendencia_168` en lugar de `ret_72`; con el fold 1 solo, gana `ret_72`. Son casi la misma información (|Spearman| 0.87) y su MI / piso en el fold 1 es casi igual (3.39 contra 3.34).

## 5. Resultado

| Variable | Familia | MI / piso | Spearman ret. 24 h | Spearman abs. 24 h | En el estado | Motivo |
|---|---|---|---|---|---|---|
| rango | volatilidad | 6.28 | +0.031 | +0.281 | sí | relevante y no redundante |
| parkinson_24 | volatilidad | 4.50 | +0.020 | +0.292 | sí | relevante y no redundante |
| ret_1 | retorno | 4.37 | -0.005 | -0.009 | sí | relevante y no redundante |
| ret_24 | retorno | 4.26 | -0.041 | -0.020 | sí | relevante y no redundante |
| ret_4 | retorno | 4.22 | -0.009 | -0.015 | sí | relevante y no redundante |
| vol_24 | volatilidad | 3.65 | +0.016 | +0.272 | no | redundante con parkinson_24 (\|Spearman\| 0.97) |
| ret_72 | retorno | 3.39 | +0.003 | -0.027 | sí | relevante y no redundante |
| tendencia_168 | tendencia | 3.34 | +0.013 | -0.030 | no | redundante con ret_72 (\|Spearman\| 0.87) |
| dist_max_168 | tendencia | 3.25 | +0.005 | -0.172 | sí | relevante y no redundante |
| ret_168 | retorno | 2.51 | +0.027 | -0.025 | sí | relevante y no redundante |
| vol_168 | volatilidad | 2.17 | +0.015 | +0.329 | sí | relevante y no redundante |
| volumen_rel | actividad | 1.53 | +0.019 | +0.051 | sí | relevante y no redundante |
| rsi_14 | tendencia | 1.13 | -0.015 | -0.017 | sí | relevante y no redundante |
| ratio_vol | volatilidad | 1.12 | +0.014 | -0.008 | sí | relevante y no redundante |
| operaciones_rel | actividad | 1.07 | +0.016 | +0.040 | no | redundante con volumen_rel (\|Spearman\| 0.90) |
| hora_cos | calendario | 0.37 | -0.001 | +0.007 | no | no supera el piso de MI |
| hora_sen | calendario | 0.21 | +0.003 | +0.003 | no | no supera el piso de MI |

MI / piso es el promedio de los tres objetivos en el train del fold 1.

![Selección del estado](../../artifacts/feature_selection.png)

**Estado de información final (12 variables, `VARIABLES_ESTADO` en `code/data.py`):** `ret_1`, `ret_4`, `ret_24`, `ret_72`, `ret_168`, `vol_168`, `rango`, `parkinson_24`, `ratio_vol`, `dist_max_168`, `rsi_14` y `volumen_rel`. Cada una se normaliza con la media y la desviación estándar del entrenamiento de su fold, congeladas para validación y prueba. A estas el entorno agrega el estado físico (capital relativo, drawdown actual y barras desde el último cierre).

## 6. Qué dicen los datos

**La información es sobre la magnitud del movimiento, no sobre su dirección.** En los cuatro folds, las variables de volatilidad tienen un Spearman con |ret 24 h| muy por encima de su piso:

| Variable | Spearman con abs. ret. 24 h (folds 1 a 4) | Piso del 95% (folds 1 a 4) |
|---|---|---|
| `rango` | 0.281, 0.276, 0.304, 0.290 | 0.112, 0.080, 0.102, 0.086 |
| `parkinson_24` | 0.292, 0.286, 0.319, 0.300 | 0.126, 0.104, 0.113, 0.101 |
| `vol_168` | 0.329, 0.318, 0.344, 0.321 | 0.134, 0.096, 0.131, 0.117 |

Con el retorno *con signo* a 24 h, en cambio, ninguna variable de volatilidad supera su piso (por ejemplo, `rango` da 0.031 a 0.034 contra un piso de 0.036 a 0.054). La información mutua tan alta contra `ret_fut_1` (de 10.2 a 16.0 veces el piso para `rango`) se explica igual: la MI detecta cualquier dependencia, incluida la de dispersión, y con volatilidad agrupada el tamaño del próximo retorno es predecible aunque su signo no lo sea. Esto es consistente con la ACF de la sección de datos: 0.31 para |r| y -0.045 para r en el rezago 1.

**La única señal de dirección estable es `ret_24`.** Su Spearman con `ret_fut_24` es -0.041, -0.040, -0.041 y -0.041 en los folds 1 a 4, contra pisos de 0.031, 0.026, 0.024 y 0.029: una reversión a la media diaria débil pero consistente. Para el diseño, esto quiere decir que el agente tiene información para dimensionar el riesgo de una operación y muy poca para acertar su dirección. Un buen resultado en prueba que dependa de acertar la dirección debe verse con sospecha.

**Persistencia y estacionariedad.**
- Las variables de volatilidad son muy persistentes: en el fold 1, la ACF en el rezago 1 es 0.995 para `parkinson_24` y 0.999 para `vol_168`, y la de `vol_168` sigue en 0.968 a las 24 horas.
- ADF rechaza raíz unitaria (p < 0.001) pero KPSS también rechaza estacionariedad (p < 0.01), lo que da conclusión "ambigua": son series que revierten a la media muy despacio (memoria larga).
- La estacionariedad no es un filtro de la regla de selección, y ninguna variable del estado sale "no estacionaria" en ningún fold. Las 17 candidatas ya se construyeron como retornos, rangos y razones, sin precios en niveles. Las que salen "ambiguas" (en el fold 1: `vol_168`, `rango`, `parkinson_24`, `ratio_vol` y `dist_max_168`) se aceptan porque ADF rechaza la raíz unitaria con p < 10⁻⁸ en los cuatro folds; con 38 mil a 65 mil observaciones, KPSS rechaza ante desviaciones pequeñas (sección de datos). Su costo es el desplazamiento que se describe a continuación.
- Implicación: su nivel típico depende del periodo, y en prueba quedan fuera de lo que el train considera normal (`feature_shift.csv`). Con el normalizador congelado de cada fold, la media de `vol_168` en prueba es de -0.81, -0.54, -0.61 y -0.49 desviaciones en los folds 1 a 4, y en el fold 1 queda bajo cero en el 98.3% de las barras. `parkinson_24` (de -0.39 a -0.70) y `rango` (de -0.28 a -0.53) se desplazan igual. El fold 1 se ajusta con 2017 a 2021 (volatilidades de régimen de 63% a 130%) y se prueba en 2023 (43%).
- Las variables de retorno conservan su media cerca de 0 en prueba, pero su dispersión es de solo 0.48 a 0.70 veces la del train: los periodos de prueba son más tranquilos que el train expansivo, que incluye 2017 y 2018. El agente ve en prueba un rango de valores más angosto que el que aprendió. Es un riesgo de cambio de distribución declarado, no corregido, y es la familia que más se degradaría ante otro cambio de régimen (sección 3.10).
- `ret_24` tiene una ACF de 0.95 en el rezago 1 solo por construcción (dos ventanas de 24 h consecutivas comparten 23 horas). En el rezago 24 su ACF es de -0.039 a -0.051 según el fold, y es estacionaria en los cuatro.

## 7. Estabilidad de la selección entre folds

Al aplicar la regla con el entrenamiento de cada fold por separado (`feature_selection_por_fold.csv`):

- **Nueve variables se eligen en los cuatro folds:** `ret_1`, `ret_4`, `ret_24`, `ret_168`, `vol_168`, `rango`, `ratio_vol`, `dist_max_168` y `rsi_14`. `hora_sen` queda fuera en los cuatro.
- **Las diferencias son entre pares casi idénticos.** En cada fold entra exactamente una variable de cada par {`parkinson_24`, `vol_24`}, {`volumen_rel`, `operaciones_rel`} y {`ret_72`, `tendencia_168`}; cuál gana cambia con el fold.
- **La única excepción es `hora_cos`**, que supera el piso solo en el fold 2.

La información que entra al estado es la misma en los cuatro folds, y las variables marginales del fold 1 (`rsi_14` con 1.13 y `ratio_vol` con 1.12 veces el piso) se eligen en los cuatro. Esto reduce la preocupación de que sean falsos positivos: con 17 variables y 3 objetivos al 95%, cabría esperar unos 2.6 cruces del piso por azar en un fold.

## 8. Alternativas rechazadas

| Alternativa | Por qué se rechazó (cifras del train del fold 1) |
|---|---|
| Incluir la hora del día (`hora_sen`, `hora_cos`) | MI / piso de 0.21 y 0.37: no superan el piso con ningún objetivo. La estacionalidad intradía de \|r\| existe (razón de 1.53 entre las 14:00 y las 05:00 UTC), pero no aporta información sobre el retorno a 1 o 24 h por encima del piso. |
| `vol_24` en vez de `parkinson_24` | \|Spearman\| de 0.97 entre ellas; `parkinson_24` tiene más MI (4.50 contra 3.65 veces el piso) porque usa máximo y mínimo, no solo cierres. |
| `tendencia_168` en vez de `ret_72` | \|Spearman\| de 0.87; MI / piso de 3.34 contra 3.39. Es prácticamente un empate; la regla toma la de mayor MI. |
| `operaciones_rel` además de `volumen_rel` | \|Spearman\| de 0.90; MI / piso de 1.07 contra 1.53. |
| Precio o log-precio en niveles | No estacionarios en los cuatro folds; el normalizador del train quedaría fuera de rango en prueba. |
| Elegir con los cuatro folds juntos | Filtra la validación y la prueba del fold 1 a través del train del fold 4 (sección 4). |
| Ventanas por filas en lugar de horas de calendario | Sesgan `vol_168` en 6.9% en 2026 y cambian la distribución entre train y prueba (sección de datos). |

## 9. Limitaciones

- **Análisis univariado.** La información mutua mide cada variable por separado; no detecta variables que solo sirven combinadas ni redundancias de más de dos variables. La ablación por familias (`FAMILIAS` en `data.py`) es la prueba multivariada, y la corre `code/experimentos.py` en validación.
- **El umbral de redundancia de 0.85 es una elección.** Con 0.80, `vol_168` y `parkinson_24` (|Spearman| máximo de 0.82 entre folds) también se considerarían redundantes.
- **Los objetivos son retornos, no el resultado de la operación.** El resultado real depende del stop, el take-profit y los costos (0.25% ida y vuelta). Una variable puede predecir retornos y aun así no mejorar la contribución neta.
- **Relaciones débiles.** El Spearman más alto con el retorno *con signo* es de 0.041 en valor absoluto. Aunque sea estable, es una señal débil frente a 0.25% de costo por operación.
