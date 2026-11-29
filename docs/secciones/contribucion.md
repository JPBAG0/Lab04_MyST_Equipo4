# Función de contribución

Autor: Ian Carlo Escalante Martínez. Borrador para integrar en `docs/reporte.pdf` (responde la pregunta 3).

Las funciones están en `code/reward.py` y la comparación en `code/experimentos.py`. Cada variante se entrenó con DQN (50,000 pasos, semillas 42, 43 y 44) en el train de los cuatro folds y se evaluó en su validación, sin corte por ruina. Son 12 modelos por variante. Las cifras están en `artifacts/variantes_validacion.csv` (una fila por fold y semilla), `artifacts/variantes_resumen.csv` (media y desviación entre folds) y `artifacts/variantes_bruto_y_costos.csv` (P&L bruto y costos por operación). La prueba no se tocó.

## 1. Las dos contribuciones

Terminal (la base):

$$C^{log} = \log\frac{V_{cierre}}{V_{apertura}}$$

Por paso, con penalización por drawdown (la alternativa):

$$C^{dd} = \log\frac{V_{cierre}}{V_{apertura}} - \lambda\,\max\big(0,\ DD^{peor} - DD^{apertura}\big),\qquad DD = 1 - \frac{V}{\bar V}$$

donde DD^peor es el drawdown de la cuenta en el peor momento de la operación, con el capital valuado a mercado barra por barra y el extremo adverso de cada barra (`peor_capital` en `env.py`). Las dos incluyen los costos de 0.125% por lado dentro de V, y las dos pagan 0 cuando el agente espera.

## 2. ¿Por paso o terminal? (pregunta 3)

Las dos contribuciones son terminales en cuanto a cuándo se pagan: completas al cierre de la operación, en la misma transición en la que se tomó la decisión de abrir. La elegida (con drawdown) usa información por paso, la trayectoria del capital barra por barra, pero la paga en ese único momento. La razón es de asignación de crédito. En la formulación semi-Markov la única decisión que tomó el agente fue abrir; todo lo que pasa después lo deciden el stop, el take-profit y el horizonte. Pagar al cierre le atribuye todo el resultado a esa decisión, en una sola transición.

Con el log del capital, pagar por paso no cambia la suma: los log-retornos de cada barra de la posición se suman de forma telescópica al log del crecimiento total. Lo único que cambiaría sería el descuento dentro de la operación. Por eso la alternativa que vale la pena probar no es "el mismo log por paso", sino una que use la trayectoria por paso: la penalización por drawdown, que necesita el capital barra por barra aunque se pague al cierre.

Qué comportamiento indeseado habría inducido la otra opción:

- Por paso con decisión en cada barra (formulación Markov). El agente tendría una acción de cierre en cada hora y una recompensa casi nula en cada una. El crédito de una buena entrada se diluye en hasta 24 transiciones descontadas, y lo más fácil de aprender es la rotación: cerrar y reabrir. Con 0.25% de costo por vuelta completa frente a una mediana de |retorno a 24 h| de 2.0% en el train del fold 1, cada rotación cuesta una octava parte del movimiento típico.
- Terminal sin penalización (la base, λ = 0). Su modo de falla lo vimos en validación: el agente sobreopera. Está en posición el 93.4% del tiempo con 483 operaciones al año, de las que 55% son cortas. Esperar paga exactamente 0 y abrir paga log-crecimiento con varianza; con el descuento por transición de SB3 (sección de formulación), 24 horas de espera se descuentan 0.79 y una operación de 24 horas solo 0.99. Ninguna señal le dice al agente que esperar también es una buena decisión.

## 3. Resultados en validación

Media entre folds de la media entre semillas; entre paréntesis, la desviación entre folds.

| Contribución | Retorno total | Sharpe | Máx. drawdown | Operaciones/año | Tiempo en posición | Bruto por operación | Costo por operación |
|---|---|---|---|---|---|---|---|
| Terminal (λ = 0) | -62.2% (4.8) | -2.01 | -68.3% | 483 | 93.4% | +0.056% | 0.250% |
| Drawdown λ = 0.5 | -57.1% (9.2) | -1.89 | -64.1% | 423 | 82.9% | +0.057% | 0.250% |
| Drawdown λ = 1 | -54.7% (11.7) | -1.96 | -62.4% | 378 | 75.6% | +0.043% | 0.250% |
| Drawdown λ = 2 | -31.9% (7.5) | -1.23 | -43.5% | 217 | 44.9% | +0.087% | 0.250% |
| Drawdown λ = 4 | -17.8% (3.7) | -0.83 | -23.0% | 85 | 18.7% | +0.329% | 0.250% |
| Drawdown λ = 8 | -1.4% (1.1) | -1.39 | -2.0% | 1.5 | 0.3% | -1.045% | 0.250% |

Lo que dicen las cifras:

1. Ninguna variante gana dinero en validación, y la mejora con λ viene de operar menos, no de operar mejor. El bruto por operación se queda entre +0.04% y +0.09% hasta λ = 2, del mismo orden que la deriva de abrir largo en cualquier barra del train del fold 1 (+0.07% por operación) y entre la tercera y la sexta parte del costo de 0.25%. En la base, el P&L bruto acumulado es +26.9% del nocional por año y los costos 120.8%.
2. La penalización tiene un modo de falla claro: colapsa hacia siempre plano. Con λ = 4, 8 de las 12 corridas hacen menos de 30 operaciones al año (una no opera nada) y las 4 de la semilla 42 operan entre 178 y 265 veces. La política es bimodal según la semilla, y la desviación entre semillas sube de 0.17 a 0.30. Con λ = 8 el agente es siempre plano en la práctica (1.5 operaciones al año). El bruto medio de +0.33% con λ = 4 sale de promediar corridas de 2 a 29 operaciones: es una muestra muy chica para tomarlo como ventaja.
3. La penalización también falla en otro sentido: castiga igual una caída que se recupera y cierra en take-profit que una que termina en stop. En la operación de referencia de la prueba (take-profit de +3.75% neto) el drawdown agregado es de 0.625% y la contribución baja de 0.0368 a 0.0305 con λ = 1. Con λ grande, las operaciones ganadoras con algo de ruido intrabarra se vuelven indeseables.

## 4. Decisión

Elegimos la contribución con penalización por drawdown y λ = 2, con este criterio escrito antes de ver la prueba: el λ más grande con el que ninguna de las 12 corridas de validación colapsa a no operar (menos de 30 operaciones al año). Con λ = 2 la corrida que menos opera hace 55 operaciones al año; con λ = 4, ocho corridas quedan por debajo de 30. Frente a la base, λ = 2 mejora el retorno en validación en 30 puntos en promedio y en cada uno de los cuatro folds (de -66.3% a -38.5%, de -57.4% a -29.9%, de -66.2% a -37.0% y de -58.7% a -22.2%).

La alternativa rechazada es la contribución terminal pura. Su objetivo es el más limpio (maximizar el log del capital final, el criterio de Kelly), pero con descuento por transición y espera pagada en 0 produce un agente que está en el mercado el 93% del tiempo y pierde por costos. El coeficiente λ es justo el tipo de hiperparámetro de moldeo que advierte el enunciado: lo ajustamos en validación, con la rejilla 0.5, 1, 2, 4 y 8, y declaramos que su efecto principal es bajar la rotación.

Modos de falla que quedan con la elección:

- Ventaja sin evidencia. Siempre plano (0%) le gana en validación a todas las variantes que operan. El resultado de λ = 2 hay que leerlo como menos pérdida por costos, no como ventaja.
- Retornos con colas. Los retornos horarios del train tienen curtosis en exceso de 34 y caídas de hasta -20% en una hora (sección de datos). El entorno supone que el stop se llena exactamente a su precio o en la apertura siguiente. En una hora así habría deslizamiento y la pérdida real sería mayor que el 2% del stop, que es justo el drawdown que la penalización cree estar midiendo bien.
- Drawdown de la cuenta y no de la operación. Una operación abierta durante un drawdown previo solo paga por lo que lo profundiza. Eso es deliberado, para no castigar dos veces la misma pérdida, pero hace que la penalización dependa de la historia del episodio, que en el entrenamiento se reinicia cada 30 días.
