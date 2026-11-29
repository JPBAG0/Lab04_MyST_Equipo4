# Análisis de fallas de producción

Autor: Juan Pablo Barba González. Borrador para integrar en `docs/reporte.pdf`.

Advertencia de interpretación. El simulador modela la política y supone que el resto del sistema es gratuito, instantáneo y perfecto: llena todo el capital al precio de apertura de la barra siguiente o exactamente al nivel del stop o del take-profit, sin impacto de mercado ni deslizamiento, sin latencia, con datos completos y a tiempo, y con un costo fijo de 0.125% por lado. Esta sección estima con nuestras cifras cuánto cambiaría el resultado si esos supuestos fallan. Como el agente ya pierde −28.5% de media en prueba con el simulador perfecto, todas las desviaciones de abajo empeoran un resultado que ya es negativo; ninguna convierte una pérdida en ganancia.

## 1. Supuestos de ejecución

- A qué precio llena el simulador. La entrada se llena en la apertura de la barra siguiente a la decisión. La salida, al nivel exacto del stop o del take-profit si la barra lo toca, en la apertura si la barra abre más allá del nivel, y al cierre de la última barra del horizonte. Todo el capital se invierte en cada operación.
- Qué pasa en la realidad con tamaño. Una orden a mercado consume la profundidad del libro y llena a un precio promedio peor que la apertura; un stop es una orden que se dispara al tocar el nivel y se llena al siguiente precio disponible, no al nivel. Con 10,000 USDT en BTCUSDT el impacto es despreciable, pero crece con el tamaño.
- Magnitud. En prueba, 1 de las 172 salidas por stop ya se llenó más allá del nivel (−3.09% en lugar de −2.25%, la peor operación de la prueba): el simulador sí modela los brincos entre barras, pero no los que pasan dentro de la barra. Con un deslizamiento de 0.05% por lado, que es un supuesto nuestro y no una cifra medida, cada operación cuesta 0.10% más; con 126.5 operaciones por fold de prueba son unos 12.7 puntos más de pérdida por fold, y el costo total por vuelta pasaría de 0.25% a 0.35%, cuando la ganancia bruta por operación del agente va de −0.24% a +0.13%.

## 2. Latencia

- Dos segundos de inferencia. El agente decide con la barra cerrada y opera en la apertura de la siguiente, así que tiene una hora para decidir: 2 segundos de inferencia caben. Lo que no se puede es llenar exactamente en la apertura si la orden sale 2 segundos después. Con la volatilidad horaria del train (0.82%), el movimiento típico en 2 segundos es 0.82% × √(2/3600) ≈ 0.02%, seis veces menor que el costo de 0.125% por lado. Es un costo adicional pequeño frente a los costos que ya hay.
- Datos con una barra de retraso. Es el riesgo más serio de la latencia, y lo medimos con el agente congelado (`con_retraso` en `code/analisis_prueba.py`): el retorno medio en prueba pasa de −28.5% a −23.3% y el Sharpe de −1.57 a −1.15. No empeora, porque el agente no usa información de corto plazo: sus variables útiles son de volatilidad y actividad, que cambian poco de una hora a la siguiente. Que una hora de retraso no le haga daño es otra señal de que no hay una ventaja rápida que proteger.

## 3. Capacidad y saturación

- Si 50 fondos operaran una estrategia similar, entrarían en la misma apertura con el mismo lado y moverían el precio contra ellos mismos: la apertura dejaría de ser un precio alcanzable. Pero el problema de fondo es anterior a la capacidad: no hay una ventaja que repartir. La ganancia bruta del agente es menor que el costo aun operando solo, y en validación la ventaja bruta fue de 3 a 6 veces menor que el costo (sección de contribución).
- Quién está del otro lado. En un mercado como BTCUSDT, del otro lado de órdenes a mercado de una hora están principalmente los creadores de mercado, que cobran el diferencial y las comisiones, y operadores con información o con horizontes distintos. Operan con nosotros porque les pagamos el costo de inmediatez en cada operación. Una estrategia que rota 289 veces su capital al año transfiere ese costo de forma sistemática.

## 4. Cambio de régimen

- La prueba cubre un año alcista de baja volatilidad (2023), otro alcista (2024), uno lateral con huecos en los datos (2025) y uno bajista corto (2026). El resultado del agente lo decidió la dirección de cada año: perdió 40% y 45% en los dos alcistas por ser corto, y 6% en 2026, cuando fue largo y BTC bajó.
- Si los próximos 12 meses se parecen a 2022 o a 2018 (bajistas de −65% y −82%), lo más probable es que el agente pierda menos o incluso gane: la semilla elegida ganó 8.2% en la validación de 2022, siendo corta en 96% de sus operaciones. No sería una ventaja, sino la misma exposición corta en un año en que conviene. Si se parecen a 2023 o 2024, perdería como en la prueba.
- Un régimen que no está en los datos, por ejemplo volatilidad muy por debajo de 2023 o un mercado lateral largo, degradaría primero las variables de volatilidad. Son las que más se desplazan respecto al entrenamiento (vol_168 queda 0.81 desviaciones por debajo de la media del train en 2023 y 0.61 en 2025, con 30% a 40% de su dispersión; `artifacts/feature_shift.csv`) y son también las que más aportan según la ablación. Con volatilidad baja, el stop fijo de 2% está a más desviaciones y casi todas las salidas son por horizonte, que es donde el costo pesa más. La incertidumbre de la creencia ya mostró este problema en 2025 y 2026, cuando los huecos del archivo la sacaron del rango del entrenamiento.
