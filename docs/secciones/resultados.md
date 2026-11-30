# Entrenamiento, validación y resultados en prueba

Autor: Juan Pablo Barba González. Borrador para integrar en `docs/reporte.pdf`.

Todas las cifras salen de una sola corrida de `python main.py --prueba` (29-nov-2026, 40 minutos en una PC de 12 núcleos) y están en `artifacts/validation_results_fold_k.csv`, `artifacts/metrics_summary.csv`, `artifacts/trade_log_fold_k.csv` y `artifacts/training_curves_fold_k.png`. La prueba se evaluó una sola vez, después de congelar el diseño del entorno (secciones de contribución y parámetros) y la regla de selección.

## 1. Procedimiento de entrenamiento

1. `check_env` de Stable-Baselines3 sobre el entorno de validación de cada fold, antes de entrenar. Pasa sin advertencias (también es la primera prueba de `tests/test_env.py`).
2. Líneas base con costos en cada tramo: siempre plano, siempre largo, aleatorio (plano, largo o corto con la misma probabilidad) y comprar y mantener. El aleatorio pierde en validación y en prueba en los cuatro folds (−53.1% de media en prueba), que es la comprobación que pide el enunciado de que el simulador no regala dinero.
3. Dos algoritmos por fold: DQN (principal) y PPO (segundo algoritmo), cada uno con las semillas 42, 43 y 44 y 50,000 pasos de decisión, sobre episodios de 30 días con inicio aleatorio dentro del train. Son 24 modelos, cuatro modelos distintos por fold y algoritmo (nunca un solo modelo evaluado en varios folds).
4. Hiperparámetros del algoritmo: los de SB3 2.9.2 sin cambios (DQN con tasa de aprendizaje 1e-4, buffer de un millón, exploración ε de 1 a 0.05 en el primer 10% de los pasos; PPO con 2,048 pasos por actualización). Lo que se buscó en validación fueron los hiperparámetros del problema, que son los que el enunciado pone en el centro: contribución y λ, horizonte, stop, take-profit, cortos, largo del episodio y creencia, con 17 variantes × 4 folds × 3 semillas (`artifacts/variantes_validacion.csv`). No se buscaron tasas de aprendizaje ni arquitecturas; lo declaramos como limitación.
5. Criterio de selección, fijado antes de ver la prueba: en cada fold va a prueba la semilla de DQN con mayor retorno total en validación. Resultó la semilla 43 en los cuatro folds. PPO se reporta como comparación y no compite en la selección.

`validation_results_fold_k.csv` contiene las dos cosas: las filas `corrida_final` (líneas base, 3 semillas de DQN y 3 de PPO de la corrida final) y las filas `busqueda_de_diseno` (las 17 variantes de diseño de ese fold, con sus 3 semillas).

## 2. Curvas de entrenamiento

![Recompensa por episodio contra pasos de entrenamiento, fold 3](../../artifacts/training_curves_fold_3.png)

En los cuatro folds la recompensa por episodio sube durante el entrenamiento en las seis corridas, pero la media móvil se queda debajo de cero en las 24: ni dentro del train el agente encuentra una forma de operar cuya contribución (log-crecimiento menos el castigo por drawdown) sea positiva en un mes típico. Las líneas verticales marcan el fin de la exploración de DQN (5,000 pasos) y la primera actualización de PPO (2,048 pasos). Las curvas de PPO se acercan a cero por arriba, y eso no es aprendizaje de una ventaja: con λ = 2, la forma más simple de no recibir recompensas negativas es no operar, y PPO converge a eso (sección 4).

## 3. Validación

Retorno total en validación de la corrida final (el agente elegido es la semilla 43 de DQN):

| Fold (validación) | Comprar y mantener | Aleatorio | DQN 42 | DQN 43 | DQN 44 | PPO 42 | PPO 43 | PPO 44 |
|---|---|---|---|---|---|---|---|---|
| 1 (2022) | −64.7% | −72.8% | −69.3% | +8.2% | −51.1% | −19.7% | 0.0% | 0.0% |
| 2 (2023) | +155.4% | −41.1% | −35.5% | −19.4% | −42.7% | −2.3% | 0.0% | 0.0% |
| 3 (2024) | +119.9% | −83.5% | −78.0% | −38.3% | −49.1% | 0.0% | 0.0% | 0.0% |
| 4 (2025) | −7.4% | −67.4% | −66.7% | −29.0% | −35.2% | 0.0% | 0.0% | 0.0% |

PPO no hizo ninguna operación en 10 de las 12 corridas de validación. La semilla 43 de DQN es la que menos opera entre las de DQN (55 a 214 operaciones al año contra 299 a 442 de la semilla 42).

## 4. Resultados en prueba

Agente elegido (DQN, semilla 43) en cada fold de prueba y comprar y mantener BTC en el mismo periodo, con el mismo costo:

| Métrica | Fold 1 (2023) | Fold 2 (2024) | Fold 3 (2025) | Fold 4 (2026, ene-abr) | Media | Desv. estándar |
|---|---|---|---|---|---|---|
| Retorno total | −39.7% | −45.0% | −23.4% | −6.0% | −28.5% | 17.6 pts |
| Retorno anualizado | −39.7% | −44.9% | −23.4% | −17.8% | −31.5% | 12.9 pts |
| Volatilidad anualizada | 17.3% | 30.4% | 26.3% | 22.7% | 24.2% | 5.5 pts |
| Sharpe | −2.84 | −1.81 | −0.89 | −0.75 | −1.57 | 0.97 |
| Sortino | −3.92 | −2.58 | −1.28 | −1.02 | −2.20 | 1.34 |
| Drawdown máximo | −40.1% | −48.0% | −29.9% | −22.1% | −35.0% | 11.4 pts |
| Calmar | −0.99 | −0.93 | −0.78 | −0.80 | −0.88 | 0.10 |
| Hit rate | 32.0% | 36.8% | 41.8% | 43.6% | 38.6% | 5.2 pts |
| Duración media (horas) | 20.0 | 17.9 | 19.1 | 16.3 | 18.3 | 1.6 |
| Rotación anual (veces el capital) | 190 | 331 | 390 | 244 | 289 | 89 |
| Operaciones | 100 | 171 | 196 | 39 | 126.5 | 71.1 |
| Comprar y mantener: retorno total | +155.4% | +119.9% | −7.4% | −10.8% | +64.3% | 86.0 pts |
| Alfa sobre comprar y mantener | −195.1 pts | −164.9 pts | −16.0 pts | +4.8 pts | −92.8 pts | 101.8 pts |
| Indexar S&P 500: retorno total | +24.0% | +23.0% | +16.1% | +4.4% | +16.9% | 9.0 pts |
| Indexar S&P 500: Sharpe | 1.70 | 1.69 | 0.87 | 1.02 | 1.32 | 0.44 |
| Indexar S&P 500: drawdown máximo | −10.3% | −8.5% | −18.9% | −9.1% | −11.7% | 4.9 pts |
| Alfa sobre el S&P 500 | −63.7 pts | −68.0 pts | −39.6 pts | −10.5 pts | −45.4 pts | 26.5 pts |

El S&P 500 se indexa con la serie diaria de FRED (`data/SP500_FRED.csv`, sección de datos), solo como referencia: no entra al estado ni a la recompensa del agente. `indexar()` en `code/evaluate.py` lo construye con las mismas fechas, el mismo costo de 0.125% por lado y solo cierres ya publicados (probado a mano en `tests/test_metricas.py`). Es el índice de precio, sin dividendos. Ninguna de las 24 corridas de DQN y PPO ni de las líneas base le gana en prueba; solo comprar y mantener BTC lo supera, en 2023 y 2024.

Las filas del S&P 500 se agregaron a `metrics_summary.csv` y `validation_results_fold_k.csv` de esta corrida sin reentrenar, con las mismas funciones de `main.py`: el benchmark no depende del agente, y la reconstrucción de comprar y mantener y del agente elegido a partir de `trade_log_fold_k.csv` reproduce exactamente las cifras guardadas. `python main.py --prueba` ya genera esas filas directamente.

![Capital del agente contra comprar y mantener BTC e indexar al S&P 500 en los cuatro folds de prueba](../figuras/capital_prueba.png)

Las figuras por fold, con siempre plano como cuarta referencia, están en `artifacts/equity_curves_test_fold_k.png`.

### Ganancia bruta contra costos

| Fold | Operaciones | Cortos | Bruto medio por operación | Costo por operación | Bruto acumulado | Costo acumulado |
|---|---|---|---|---|---|---|
| 1 (2023) | 100 | 98% | −0.24% | 0.25% | −24.1% | 25.0% |
| 2 (2024) | 171 | 81% | −0.08% | 0.25% | −13.0% | 42.7% |
| 3 (2025) | 196 | 79% | +0.13% | 0.25% | +25.8% | 49.0% |
| 4 (2026) | 39 | 18% | +0.12% | 0.25% | +4.6% | 9.8% |

En los dos años alcistas (2023 y 2024) el agente pierde incluso antes de costos, porque casi todas sus operaciones son cortas. En 2025 y 2026 su ganancia bruta es positiva pero es la mitad del costo. Es lo mismo que se vio en validación: la ventaja bruta, cuando existe, es de 3 a 6 veces menor que el costo de 0.25% por vuelta completa.

### Las tres semillas y el segundo algoritmo

| Fold | DQN 42 | DQN 43 (elegida) | DQN 44 | PPO (3 semillas) |
|---|---|---|---|---|
| 1 (2023) | −81.7% | −39.7% | −21.2% | 0.0%, 0.0%, 0.0% |
| 2 (2024) | −60.0% | −45.0% | −56.4% | 0.0%, −2.3% (1 operación), 0.0% |
| 3 (2025) | −23.0% | −23.4% | −21.8% | 0.0%, 0.0%, 0.0% |
| 4 (2026) | −20.7% | −6.0% | −9.0% | 0.0%, 0.0%, 0.0% |

Las 12 corridas de DQN pierden en prueba. La desviación entre semillas va de 0.9 puntos (fold 3) a 31.0 puntos (fold 1): en el fold 1, la semilla elegida con validación no fue la mejor en prueba (la 44 perdió 21.2% contra 39.7%), que es lo esperable cuando el criterio de selección elige entre políticas sin ventaja. PPO hizo una sola operación en las 12 corridas de prueba.
