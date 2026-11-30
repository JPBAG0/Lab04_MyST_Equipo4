# Preguntas de análisis

Autor: Juan Pablo Barba González, con las cifras de las secciones de Gian e Ian. Borrador para integrar en `docs/reporte.pdf`.

Las preguntas 1 a 3 se responden con detalle en las secciones de datos, selección de variables y contribución; aquí va la respuesta corta. Las preguntas 4 a 7 y el análisis de operaciones (sección 3.9 del enunciado) usan la corrida final de `python main.py --prueba` y `code/analisis_prueba.py`, que vuelve a recorrer la prueba con los agentes ya congelados sin elegir ni ajustar nada.

## 1. Regímenes del entrenamiento

Once regímenes entre 2017-08 y 2024-12, fechados con picos y valles sobre el cierre diario (ventana de 90 días, fases de al menos 20% y 60 días). Son de cuatro tipos: alcistas de volatilidad extrema (R1: +343%, volatilidad de 130%), bajistas largos y profundos (R2: −82% y R8: −76%, casi un año cada uno), colapsos rápidos (R6: −51% en 98 días) y alcistas de baja volatilidad (R9: +349% con 43% de volatilidad). El fechado no cambia en 12 de 18 combinaciones de sus parámetros (todas las de ventana de 90 y 120 días); con ventana de 60 días salen de 9 a 17 regímenes.

## 2. Contenido del estado de información

La autocorrelación del retorno horario es −0.045 en el rezago 1, y la de su valor absoluto es 0.31 y sigue en 0.14 a las 168 horas. El precio y el log-precio no son estacionarios y el retorno sí, en los cuatro folds (ADF y KPSS). Por eso el estado no incluye el precio en niveles y sí varias medidas de volatilidad. Las 12 variables se eligieron por información mutua contra un piso de desplazamientos circulares y por redundancia (|Spearman| ≥ 0.85), solo con el train del fold 1. La alternativa rechazada fue la hora del día, que no supera el piso de información mutua.

## 3. ¿Contribución por paso o terminal?

Terminal: se paga completa al cierre de la operación, en la misma transición en la que se decidió abrir, como log-crecimiento del capital menos λ = 2 por el drawdown que agrega la operación. Con la contribución por paso y decisión en cada barra, el crédito de una entrada se diluye en hasta 24 transiciones casi nulas y lo fácil de aprender es rotar, que con 0.25% por vuelta es lo más caro. Con la terminal sin castigo (λ = 0), el agente estaba en posición el 93% del tiempo y hacía 483 operaciones al año.

## 4. Variación entre folds

| Fold (prueba) | Agente | Comprar y mantener | Operaciones | Cortos | Correlación con BTC |
|---|---|---|---|---|---|
| 1 (2023) | −39.7% | +155.4% | 100 | 98% | −0.39 |
| 2 (2024) | −45.0% | +119.9% | 171 | 81% | −0.37 |
| 3 (2025) | −23.4% | −7.4% | 196 | 79% | −0.34 |
| 4 (2026, ene-abr) | −6.0% | −10.8% | 39 | 18% | +0.32 |
| Media ± desv. | −28.5% ± 17.6 | +64.3% ± 86.0 | 126.5 | | −0.19 ± 0.35 |

El agente pierde en los cuatro folds, así que la dispersión no es entre ganar y perder sino en cuánto pierde. El fold más débil es el 2 (2024), seguido del 1 (2023). Lo que los explica es la dirección del año combinada con el lado que el agente prefirió: en 2023 y 2024 BTC subió 155% y 120%, y el agente fue corto en 98% y 81% de sus operaciones, con pérdida bruta incluso antes de costos (−0.24% y −0.08% por operación). En 2026 fue largo en 82% de las operaciones, operó 39 veces y perdió 6%, mientras BTC caía 11%.

Dos factores agravan los folds 1 y 2. El fold 1 se prueba en 2023, dentro de R9 (volatilidad de 43%), cuando entrenó solo con regímenes de 63% a 130% de volatilidad: en 2023, vol_168 queda en promedio 0.81 desviaciones por debajo de la media del train (`feature_shift.csv`). Y la preferencia por los cortos tiene un origen identificable: el train del fold 1 tiene 49% de los días en regímenes bajistas y la validación de 2022 premió a la semilla 43 por ser corta en un año de −65% (96% de sus 55 operaciones de validación fueron cortas, y ganó 8.2%). La selección por validación eligió una política que encajaba con el año anterior.

## 5. ¿Supera a comprar y mantener y a indexar al S&P 500 después de costos?

No a comprar y mantener: el alfa medio es de −92.8 puntos (de −195.1 a +4.8), y solo es positivo en 2026, cuando BTC cayó. Tampoco al S&P 500: indexar gana +16.9% de media (de +4.4% a +24.0%) y el alfa del agente es negativo en los cuatro folds (−45.4 puntos de media, de −68.0 a −10.5). Ni siquiera en 2026, el único fold en que el agente le gana a BTC, supera al S&P (−6.0% contra +4.4%). Tampoco supera a quedarse en efectivo, que gana en los cuatro folds con 0%.

Lo que mide nuestro resultado es el costo de rotación más la exposición direccional residual del agente, no una ventaja. La ganancia bruta por operación en prueba va de −0.24% a +0.13%, contra un costo de 0.25% por vuelta completa; en 2025, el mejor año en bruto, la ganancia bruta acumulada fue +25.8% del nocional y los costos 49.0%. Lo que sobra después de costos es una apuesta corta casi permanente, cuyo resultado lo decide si el año sube o baja.

## 6. Sensibilidad al supuesto intrabarra y al retraso de una barra

| Supuesto (prueba, media de 4 folds) | Retorno | Sharpe | Operaciones | Operaciones ambiguas |
|---|---|---|---|---|
| Base: stop primero | −28.5% | −1.57 | 126.5 | 0 |
| Take-profit primero | −28.5% | −1.57 | 126.5 | 0 |
| Datos con una barra de retraso | −23.3% | −1.15 | 121.5 | 0 |

- Intrabarra. Ninguna de las 506 operaciones de prueba tocó el stop y el take-profit en la misma barra, así que el supuesto contrario no cambia nada. Es consistente con el train, donde la ambigüedad afecta solo a 0.21% de las operaciones con 24 h, 2% y 4% (sección de parámetros).
- Retraso de una barra (`con_retraso` en `code/analisis_prueba.py`: en t el agente ve las variables de t−1 y sigue llenando en la apertura de t+1). El resultado no empeora: mejora en tres folds (de −45.0% a −24.0% en 2024) y empeora en uno (de −23.4% a −29.7% en 2025). Si el agente usara información de corto plazo, atrasarla una hora le haría daño. Que no se lo haga confirma que su resultado no viene de una señal rápida: cambiar la información de entrada cambia qué operaciones hace, pero no la calidad de ellas.

## 7. Ablación por familia de variables y segundo algoritmo

Ablación (`code/experimentos.py`, en validación, DQN con λ = 2, 4 folds × 3 semillas; la prueba no se tocó):

| Estado | Retorno en validación | Desv. entre folds | Operaciones al año |
|---|---|---|---|
| Completo | −31.9% | 7.5 pts | 217 |
| Sin retornos | −32.0% | 21.3 pts | 202 |
| Sin volatilidad | −46.9% | 12.5 pts | 292 |
| Sin tendencia | −7.6% | 18.0 pts | 77 |
| Sin actividad | −52.6% | 11.4 pts | 284 |

![Ablación por familia de variables](../figuras/ablacion_familias.png)

- Retornos: quitarlos no cambia la media y triplica la dispersión entre folds. Es lo esperado de variables que casi no dicen la dirección.
- Volatilidad y actividad: quitarlas empeora 15 y 21 puntos y hace que el agente opere más. Son las que le dicen cuándo no operar, que es lo único útil que aprendió.
- Tendencia (dist_max_168 y rsi_14): quitarla mejora 24 puntos, pero porque el agente opera 77 veces al año en vez de 217, igual que pasa al subir λ a 4. No la quitamos del estado: ya probamos 17 variantes en validación y quedarse con la mejor de todas sería ajustar a la validación, y la mejora viene de operar menos, no de una mejor señal.

Segundo algoritmo. PPO (una política PFA, que mapea el estado directo a la acción) con la misma contribución converge a siempre plano: 0 operaciones en 11 de las 12 corridas de prueba y una sola operación en la otra. DQN (una política VFA, que aproxima el valor de cada acción) sigue operando de 33 a 415 veces por fold y pierde en las 12 corridas (−34.0% de media). Con los costos y la información de este estado, la política óptima que conocemos es no operar, y PPO la encontró; DQN no, en parte porque el descuento por transición de SB3 abarata estar en posición frente a esperar (sección de formulación).

## Análisis de operaciones (sección 3.9)

### Las tres operaciones con mayor pérdida

Se ordenan por rendimiento neto sobre el nocional, que es comparable entre folds aunque el capital cambie. La primera es la única que perdió más que el stop; las otras 171 salidas por stop empatan en −2.25% (2% más los costos), así que la segunda y la tercera representan a ese grupo: en empate quedan las primeras en el tiempo. En dólares, las dos siguientes serían cortos de enero de 2025 en el fold 3 (−242 y −237 USDT, abiertos con más capital en la cuenta).

`artifacts/peores_operaciones.csv` trae, para cada una, las 12 variables de mercado sin normalizar y en z (como las vio el agente) y el estado físico en el momento de la decisión, una barra antes de la entrada.

| | Fold 4 | Fold 1 | Fold 1 |
|---|---|---|---|
| Decisión / entrada (UTC) | 2026-03-12 06:00 / 07:00 | 2023-11-08 01:00 / 02:00 | 2023-12-26 17:00 / 18:00 |
| Lado y precio de entrada | corto a 69,501 | corto a 35,375 | corto a 42,010 |
| Salida | 2026-03-13 01:00, stop a 71,476 | 2023-11-08 23:00, stop a 36,083 | 2023-12-27 10:00, stop a 42,850 |
| Resultado neto | −3.09% | −2.25% | −2.25% |
| Retorno 24 h / 168 h antes | −0.6% / −4.3% | +1.2% / +2.5% | −3.6% / +0.4% |
| RSI 14 (z) | −1.16 | +1.19 | −1.96 |
| Volumen relativo (z) | −0.28 | −1.09 | +2.16 |
| Volatilidad parkinson_24 (z) | −0.28 | −0.70 | −0.63 |
| Drawdown de la cuenta antes | −10.8% | −24.8% | −37.2% |

Interpretación:

- Las tres son cortos que terminaron en stop, y las tres se abrieron en volatilidad por debajo de la media del train (z de −0.28 a −0.70), cuando un stop de 2% está a más desviaciones del precio y solo lo toca un movimiento con dirección.
- No hay una lógica común de dirección: la segunda se abrió después de una subida (RSI alto, apuesta a la reversión), y la primera y la tercera después de caídas (RSI bajo, apuesta a la continuación). Es lo que se espera de un agente cuyas variables no predicen la dirección: el lado de la operación es casi ruido y el sesgo corto viene de los años bajistas del train.
- La primera perdió más que el stop: el precio abrió una barra más allá del nivel de 2% y el entorno llenó en esa apertura (−2.84% bruto, −3.09% neto). Es la única de las 172 salidas por stop de la prueba en que pasó.
- Qué tendría que cambiar. En el estado, una variable de tendencia de semanas o meses (la de 168 horas es demasiado corta para distinguir 2023 de 2022), para que el lado no dependa del sesgo del train. En la gestión de riesgo, un stop proporcional a la volatilidad estimada (la creencia de la formulación) en vez de 2% fijo, y un límite de exposición corta cuando la cuenta ya está en drawdown: la tercera operación se abrió con la cuenta en −37%. En la contribución, el castigo por drawdown ya existe, pero se mide contra el pico de un episodio de 30 días y nunca vio drawdowns de −37% en el entrenamiento.

### Periodo de mayor drawdown

![Precio, operaciones y capital del agente en el periodo de mayor drawdown](../../artifacts/mayor_drawdown_test.png)

El mayor drawdown de la prueba es el del fold 2: −48.0%, desde el pico del 3-ene-2024 hasta el 31-dic-2024, sin recuperarse. No hubo un evento puntual: fue un sangrado de todo el año. El agente abrió 171 operaciones, 138 de ellas cortas, mientras BTC pasaba de unos 42,000 a 93,000 USDT con un tramo casi vertical en noviembre. Ninguna operación perdió más de 2.25%; la cuenta cayó por acumulación de stops en cortos (68 salidas por stop) y del costo de 0.25% en cada una de las 171 operaciones. En el fold 1 pasó lo mismo en 2023 (−40.1%, del 10-mar al 31-dic). Los drawdowns de los otros folds son −29.9% (2025) y −22.1% (2026, en solo 22 días).

### Correlación con BTC

Correlación de los retornos horarios del agente con los de BTC en prueba (incluye las horas sin posición): −0.39, −0.37, −0.34 y +0.32 por fold, −0.19 de media, con betas de −0.16, −0.21, −0.20 y +0.15. La correlación no es alta en valor absoluto porque el agente está fuera del mercado buena parte del tiempo, pero su signo sigue al lado que prefiere en cada año: negativo en los tres folds donde fue corto, positivo en 2026 donde fue largo. El agente es en la práctica un corto filtrado de beta baja, no una estrategia neutral; su resultado se explica por la dirección de BTC más el costo de rotar.
