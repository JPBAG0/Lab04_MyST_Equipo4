# Justificación de los parámetros del entorno

Autor: Ian Carlo Escalante Martínez. Borrador para integrar en `docs/reporte.pdf`.

Los parámetros están en `ParametrosEnv` (`code/env.py`) y `LARGO_EPISODIO` (`code/train.py`). Cada uno se sustenta con dos fuentes:

- Estadísticas del train, sin RL (`artifacts/parametros_train.csv`, función `estadisticas_parametros`). Se abre una operación en cada barra del train de cada fold, larga y corta, con las mismas reglas del entorno, y se mide cómo se cierra. Rejilla de un factor a la vez alrededor de (24 h, 2%, 4%). Las cifras de abajo son del train del fold 1 (2017-08 a 2021-12, operaciones largas); las del fold 4 van en la misma dirección.
- Variantes entrenadas con DQN y evaluadas en validación (`artifacts/variantes_resumen.csv`), igual que en la sección de contribución: 4 folds × 3 semillas por variante.

Un punto de partida: en la rejilla completa, abrir en cualquier barra pierde después de costos en todas las combinaciones (P&L neto medio entre -0.10% y -0.36% por operación). Los parámetros no se pueden elegir por la rentabilidad de entradas al azar, y tampoco se debe, porque eso solo ajustaría la deriva del train. Se eligen por cuatro criterios: que el costo sea chico frente al movimiento típico, que el horizonte siga actuando, que la ambigüedad intrabarra sea marginal y que la pérdida por operación quede acotada.

## 1. Horizonte: 24 horas

| Horizonte | Sale por horizonte | Sale por stop | Sale por take-profit | Duración media (barras) | Mediana de |retorno bruto| |
|---|---|---|---|---|---|
| 6 h | 70.8% | 23.3% | 5.9% | 5.2 | 0.90% |
| 12 h | 53.8% | 34.8% | 11.4% | 9.0 | 2.00% |
| 24 h (elegido) | 33.8% | 46.8% | 19.4% | 14.2 | 2.00% |
| 48 h | 16.6% | 56.3% | 27.2% | 20.0 | 2.00% |
| 72 h | 9.2% | 60.3% | 30.5% | 23.0 | 2.00% |

- Elección. Con 24 horas las tres reglas de cierre actúan: un tercio de las operaciones sale por horizonte, casi la mitad por stop y una de cada cinco por take-profit. Además 24 horas es el horizonte con el que Gian midió la información de las variables: Spearman de 0.28 a 0.34 con |retorno a 24 h|.
- Alternativa rechazada 1: 6 horas. El movimiento típico es de 0.90%, así que el costo de 0.25% por vuelta completa se come el 28% de él. Y 7 de cada 10 operaciones terminan por tiempo: el stop y el take-profit casi no actúan.
- Alternativa rechazada 2: 72 horas. El horizonte deja de importar (9.2% de las salidas) y la operación se vuelve una apuesta a qué barrera se toca primero, con 60% de salidas por stop. En validación, 72 horas pierde menos que 24 con la contribución terminal (-42.8% frente a -62.2%) porque opera menos (311 frente a 483 operaciones al año). Con la contribución elegida (λ = 2) la ventaja se reduce a 5 puntos (-26.7% frente a -31.9%), por debajo de la desviación entre semillas (0.30 y 0.27), y la dispersión entre folds se duplica (14.3 frente a 7.5 puntos). No es una mejora que se distinga del ruido.
- Lo que el horizonte en horas corrige. Hasta 2024 casi no hay diferencia entre 24 filas y 24 horas, pero desde 2025 el archivo omite barras (sección de datos). Por eso el entorno mide el horizonte en horas de calendario.

## 2. Stop-loss: 2%

| Stop | Sale por stop | Sale por horizonte | Operaciones con P&L neto positivo | Ambiguas |
|---|---|---|---|---|
| 1% | 69.3% | 16.9% | 26.5% | 0.31% |
| 2% (elegido) | 46.8% | 33.8% | 39.9% | 0.21% |
| 3% | 32.6% | 45.6% | 45.1% | 0.12% |
| 5% | 16.9% | 59.4% | 49.2% | 0.07% |

- Elección. El stop acota la pérdida de una operación en unos 2.25% del capital con costos (más si la barra abre más allá del stop), y sigue siendo la principal razón de salida sin dominar.
- Alternativa rechazada 1: 1%. Siete de cada diez operaciones terminan en stop y solo 26.5% ganan después de costos. El costo de 0.25% es la cuarta parte de la distancia al stop: la operación nace con un cuarto del margen ya gastado.
- Alternativa rechazada 2: 5%. El stop casi no actúa (16.9%), queda más lejos que el take-profit de 4% y deja pérdidas de 5% por operación, que con todo el capital invertido son 5% de la cuenta en una sola decisión.
- Relación con la creencia. La volatilidad horaria de los regímenes del train va de 0.67% a 1.39% (63% a 130% anual, sección de datos), así que la desviación de un movimiento de 24 horas es de 3.3% a 6.8%. Un stop de 2% está a 0.3 a 0.6 desviaciones: el stop lo dispara a menudo el ruido y no solo una mala entrada. Ese es el motivo de fondo del 46.8% de salidas por stop, y es la cantidad que estima el componente de creencia.

## 3. Take-profit: 4%

| Take-profit | Sale por take-profit | Sale por horizonte | Operaciones con P&L neto positivo | Ambiguas |
|---|---|---|---|---|
| 2% | 40.2% | 19.4% | 48.3% | 0.61% |
| 4% (elegido) | 19.4% | 33.8% | 39.9% | 0.21% |
| 6% | 9.6% | 42.1% | 38.1% | 0.06% |
| 8% | 5.3% | 46.0% | 37.6% | 0.02% |

- Elección. Una relación de 2 a 1 con el stop: una ganancia por take-profit (4% - 0.26% de costos) compensa casi dos pérdidas por stop (2% + 0.25%).
- Alternativa rechazada 1: 2%. Más operaciones ganan (48.3%), pero cada ganancia neta es de 1.75%, menor que la pérdida de 2.25% de un stop, y las operaciones ambiguas se triplican (0.61% frente a 0.21%). El supuesto de stop primero pesa más en el resultado.
- Alternativa rechazada 2: 6% u 8%. El take-profit casi no se alcanza (9.6% y 5.3%) y las salidas por horizonte suben a 42% y 46%: el parámetro se vuelve decorativo.
- Ambigüedad con los valores elegidos. 0.21% de las operaciones largas y 0.15% de las cortas tocan stop y take-profit en la misma barra. Bajo el supuesto contrario (take-profit primero), el P&L neto medio por operación sube 0.01 puntos porcentuales. La sensibilidad del agente entrenado a este supuesto va en la sección de resultados.

## 4. Permitir cortos: sí

- Elección. El agente puede abrir largo o corto.
- Evidencia del train. De los 1,597 días del train del fold 1, 775 (49%) caen en regímenes bajistas (R2, R4, R6 y el inicio de R8 en la sección de datos), con caídas de hasta -84%. Sin cortos, en la mitad del train la única forma de no perder es esperar.
- Evidencia de validación. Sin cortos el retorno medio parece mejor (-51.9% frente a -62.2%), pero la dispersión entre folds sube de 4.8 a 30.1 puntos: -84.3% en 2022 (bajista) y -15.5% en 2023 (alcista), frente a -66.3% y -57.4% con cortos. Sin cortos el agente se vuelve un largo filtrado cuyo resultado lo decide la dirección del año, que es justo lo que la pregunta 5 nos pide no confundir con una ventaja. Una estrategia que pierde 84% en un fold no equivale a una que pierde parecido en los cuatro.
- Lo que cuesta. En el train la deriva juega contra los cortos: abrir corto en cualquier barra pierde 0.28% neto por operación frente a 0.18% el largo.

## 5. Largo del episodio: 30 días con inicio aleatorio

El mercado opera 24/7, así que el episodio es una decisión de diseño. En entrenamiento, un episodio son 720 barras con inicio aleatorio dentro del train, con capital y pico reiniciados en 10,000. En validación y prueba, el episodio es el año completo.

- Evidencia de validación. 7 días: -62.9%; 30 días: -62.2%; 90 días: -61.5%. Las diferencias son de menos de un punto, muy por debajo de la desviación entre semillas (0.12 a 0.18). El largo del episodio no mueve el resultado.
- Por qué 30 días. El train del fold 1 (38,000 barras) contiene unas 53 ventanas de 30 días que no se traslapan, y el régimen más corto del train (R6, 98 días) contiene tres completas. Con 90 días serían 17 ventanas y un régimen corto quedaría mezclado con sus vecinos en casi todos los episodios. Con 7 días el agente casi nunca ve una racha de pérdidas de más de una semana.
- Alternativa rechazada: un solo episodio con todo el train. Todos los episodios empezarían en agosto de 2017 con capital de 10,000, y la primera parte del train (el máximo de 2017 y el desplome de 2018) pesaría mucho más en lo que se aprende.
- Lo que se pierde, de forma explícita:
  - La capitalización de más de 30 días: el capital se reinicia cada mes en entrenamiento y no en evaluación.
  - Los drawdowns largos. El de 2018 (R2) duró 364 días y llegó a -84%. En entrenamiento la variable física de drawdown nunca baja de -50% (corte por ruina) y casi siempre se queda en lo que cabe en un mes. En validación, sin corte, la base llega a -68.3%: el agente ve valores de su estado físico que nunca vio entrenando.
  - Los efectos de fin de episodio. La truncación a los 30 días es artificial; SB3 la trata como truncación (hace bootstrap con el valor del estado siguiente) y no como fin del problema.

## 6. Descuento

SB3 aplica γ = 0.99 por transición, no por hora real. Lo declaramos en la formulación: favorece estar en posición frente a esperar, y es una de las causas del sobreoperar que la penalización por drawdown corrige.

## 7. Resumen de la configuración

| Parámetro | Valor | Alternativa rechazada | Cifra que decide |
|---|---|---|---|
| Horizonte | 24 h de calendario | 6 h y 72 h | 6 h: 70.8% de salidas por tiempo; 72 h: 9.2% y una mejora en validación menor que el ruido entre semillas |
| Stop | 2% | 1% y 5% | 1%: 69.3% de salidas por stop; 5%: 16.9% |
| Take-profit | 4% | 2% y 8% | 2%: 3 veces más ambigüedad; 8%: 5.3% de salidas por take-profit |
| Ambigüedad intrabarra | stop primero | take-profit primero | 0.21% de operaciones afectadas en el train |
| Cortos | permitidos | solo largos | dispersión entre folds de 30.1 frente a 4.8 puntos |
| Episodio de entrenamiento | 30 días, inicio aleatorio | 7 y 90 días | diferencia menor a 1 punto en validación |
| Corte por ruina | 50%, solo en entrenamiento | también en evaluación | con corte, el agente del fold 1 quedaba topado en -50% |
| Contribución | log-crecimiento con drawdown, λ = 2 | terminal pura | 30 puntos mejor en validación en los cuatro folds |
| Componente de creencia en la observación | no | sí | -34.0% frente a -31.9% con λ = 2; sin mejora |
