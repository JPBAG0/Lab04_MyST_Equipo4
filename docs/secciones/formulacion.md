# Formulación como problema de decisión secuencial

Autor: Ian Carlo Escalante Martínez. Borrador para integrar en `docs/reporte.pdf`.

La formulación sigue el marco de Powell de la sesión 11 (Sequential Decision Analytics): los cinco elementos (estado, decisión, información exógena, transición y objetivo con su contribución), con la notación de las láminas: S_t = (R_t, I_t, B_t), x_t = X^π(S_t), W_{t+1}, S_{t+1} = S^M(S_t, x_t, W_{t+1}) y C(S_t, x_t, W_{t+1}). Todo lo que se describe aquí está implementado en `code/env.py` (entorno y transición), `code/reward.py` (contribución y contabilidad) y `code/creencia.py` (componente de creencia), y las cifras salen de `code/experimentos.py` (`artifacts/parametros_train.csv` y `artifacts/variantes_validacion.csv`).

## 1. Tiempo y épocas de decisión

El reloj del mercado es la barra horaria t (hora UTC de apertura). El agente no decide en cada barra: decide solo cuando está plano. Si abre una posición, el entorno la lleva hasta su cierre y la siguiente decisión ocurre en la barra de salida. Las épocas de decisión son

$$\tau_0 < \tau_1 < \tau_2 < \dots,\qquad \tau_{n+1} = \tau_n + d_n$$

donde la duración d_n es 1 si el agente espera y es la duración real de la operación (de 1 a 24 horas) si abre. La frecuencia de decisión es endógena: depende de cuándo se cierran las posiciones. Esto es un proceso semi-Markov, y el replay buffer de SB3 recibe una transición por época: (estado en la apertura, acción, contribución en el cierre, estado en el cierre), con la duración real en `info["duracion"]`.

## 2. Variables de estado

$$S_{\tau} = (R_{\tau},\; I_{\tau},\; B_{\tau})$$

### Estado físico R (recursos)

| Componente | Símbolo | En la época de decisión | Dentro de la posición |
|---|---|---|---|
| Posición | x | 0 (plano, siempre) | +1 largo o -1 corto |
| Precio de entrada | p^e | no aplica | apertura de la barra siguiente a la decisión |
| Tiempo en posición | h | 0 | horas desde la entrada |
| Efectivo (capital) | V | capital tras el último cierre | capital de entrada; la posición se valúa a mercado aparte |
| Pico del capital | V̄ | máximo histórico de V | se actualiza al cierre |
| Horas planas | m | barras desde el último cierre | 0 |

Como el agente solo decide plano, posición, precio de entrada y tiempo en posición valen siempre 0 o no aplican en las épocas de decisión. No los metemos en la observación porque serían constantes: lo que sí ve son las tres físicas que cambian entre decisiones (`_obs` en `env.py`):

$$\log(V/V_0),\qquad V/\bar V - 1\ \text{(drawdown actual)},\qquad \min(m, 24)/24$$

Precio de entrada, stop, take-profit y tiempo en posición sí forman parte del estado que usa la transición mientras la posición está abierta (`_simular_operacion`).

### Estado de información I (lo observado)

Las 12 variables de mercado de `VARIABLES_ESTADO` en `code/data.py`: ret_1, ret_4, ret_24, ret_72, ret_168, vol_168, rango, parkinson_24, ratio_vol, dist_max_168, rsi_14 y volumen_rel. Todas usan barras hasta t, con ventanas medidas en horas de calendario, y se normalizan con la media y la desviación del entrenamiento de cada fold, congeladas en validación y prueba. La justificación con autocorrelación, estacionariedad e información mutua está en la sección de selección de variables.

### Estado de creencia B (lo estimado, con su incertidumbre)

Lo que el agente no observa y tiene que estimar es la volatilidad que va a enfrentar la operación: de ella depende si el precio toca el stop de 2% o el take-profit de 4% antes de 24 horas. La modelamos como una creencia bayesiana sobre la precisión de los retornos horarios (`code/creencia.py`):

$$r_t \mid \lambda_t \sim N(0,\ 1/\lambda_t),\qquad \lambda_t \mid \mathcal{F}_t \sim \mathrm{Gamma}(\alpha_t,\ \beta_t)$$

con actualización conjugada y olvido por hora de calendario (h_t son las horas desde la barra anterior):

$$\alpha_t = \delta^{h_t}\,\alpha_{t-1} + \tfrac{1}{2},\qquad \beta_t = \delta^{h_t}\,\beta_{t-1} + \tfrac{1}{2} r_t^2$$

El retorno solo se usa si la barra anterior está exactamente una hora antes; después de un hueco del archivo la creencia olvida sin recibir datos. De (α, β) salen las dos cantidades de la creencia:

$$\hat\sigma_t^2 = E[1/\lambda_t] = \frac{\beta_t}{\alpha_t - 1},\qquad \mathrm{CV}(1/\lambda_t) = \frac{1}{\sqrt{\alpha_t - 2}}$$

La primera es la volatilidad esperada y la segunda su incertidumbre relativa. Con datos completos, β/(α-1) se comporta como la varianza exponencial de la lámina 12 de la sesión 11, σ²_{t+1} = λσ²_t + (1-λ)r²_{t+1}, con λ = δ: la media de la creencia es la misma estadística recursiva de clase. Lo que agrega el planteamiento bayesiano es la incertidumbre, que es lo que la sesión 11 pide para B_t ("una estimación y su incertidumbre"). La sesión 12 hace la misma distinción en pares: μ̂ y σ̂ del spread son creencias, no observaciones, y la ventana móvil es una creencia burda. Por eso no tomamos vol_168 (una ventana móvil) como componente de creencia.

- Elección de δ. La predictiva del siguiente retorno es t de Student con 2α grados de libertad, y δ se eligió maximizando su log-verosimilitud en el train del fold 1 (`elegir_delta`; la tabla completa está en `artifacts/creencia_delta.csv`). La verosimilitud crece al acortar la memoria: 3.494 nats por barra con δ = 0.99, 3.553 con 0.97, 3.607 con 0.90 y 3.618 con 0.85 (mismo orden en el train del fold 4). Con δ menor a 0.75 el estado estable α = 1/(2(1-δ)) queda por debajo de 2 y la varianza a posteriori deja de existir. Tomamos δ = 0.90 (vida media de 6.6 horas, α estable de 5): está a 0.011 nats del mejor valor probado y deja la incertidumbre bien definida. La alternativa rechazada es δ = 0.99, la memoria de una semana parecida a vol_168, que pierde 0.113 nats por barra.
- Qué aporta. El nivel σ̂ casi repite lo que ya está en I: su Spearman con parkinson_24 es 0.94 y con vol_168 es 0.78 en el train del fold 1. Lo nuevo es la incertidumbre, que tiene Spearman de 0.03 con σ̂ y de 0.06 o menos con las variables de volatilidad de I. En el entrenamiento α casi no se mueve (media de 4.98 a 5.00 por año), pero en 2025 y 2026 baja a una media de 4.70 y 4.55 con mínimos de 2.0, porque el archivo omite barras. Con el normalizador del fold 1, la incertidumbre promedia 2.5 desviaciones en 2025 y 3.8 en 2026 (entre -0.10 y 0.03 de 2017 a 2024), y queda recortada en ±10 en 3.1% y 4.4% de las barras. Es la única variable del estado que le avisa al agente que sus datos se degradaron, y al mismo tiempo es una variable que nunca vio variar en el entrenamiento.
- Decisión en validación. Con la contribución terminal, agregar la creencia a la observación cambia el retorno medio de -62.2% a -57.9%, pero la dispersión entre folds sube de 4.8 a 17.5 puntos (2022 empeora de -66.3% a -81.0%). Con la contribución elegida (λ = 2) empeora de -31.9% a -34.0%. Ninguna diferencia supera la desviación entre semillas (0.12 a 0.27). Por eso la creencia no entra a la observación del agente (`CON_CREENCIA = False` en `data.py`). La política es una función de una parte del estado, como permite el marco de Powell: B se sigue calculando y es la cantidad que determina a cuántas desviaciones quedan el stop fijo de 2% y el take-profit de 4% (sección de parámetros). Se rechaza la alternativa de incluirla también porque su incertidumbre está fuera del rango del entrenamiento justo en los años de prueba 2025 y 2026.

## 3. Variables de decisión

$$x_{\tau} \in \mathcal{X}(S_\tau) = \{0: \text{esperar una barra},\ 1: \text{abrir largo},\ 2: \text{abrir corto}\}$$

- El agente solo decide cuando está plano. No hay acción de cierre explícita (el cuarto evento de cierre del enunciado): la posición se cierra por horizonte, stop o take-profit.
- La acción abre con todo el capital disponible (nocional = V, sin apalancamiento).
- Acción inválida. Si `permite_cortos = False`, la acción 2 se trata como esperar y se marca en `info["accion_invalida"]`. No se castiga: el espacio de acciones de SB3 es fijo y castigarla solo agregaría un coeficiente más que ajustar.
- Alternativa rechazada: decidir en cada barra con una acción de cierre. Convertiría el problema en Markov con paso de una hora, pero el agente tendría que aprender a no rotar: con costos de 0.25% por vuelta completa y una mediana de |retorno a 24 h| de 2.0% en el train del fold 1, cada cierre prematuro cuesta una octava parte del movimiento típico. Además el crédito de una operación se repartiría en hasta 24 transiciones con recompensa casi nula, y el stop y el take-profit dejarían de ser reglas fijas que se pueden auditar en la bitácora.

## 4. Información exógena

$$W_{t+1} = (o_{t+1},\ h_{t+1},\ l_{t+1},\ c_{t+1},\ v_{t+1},\ n_{t+1},\ \text{fecha}_{t+1})$$

La vela siguiente: apertura, máximo, mínimo, cierre, volumen, número de operaciones y su marca de tiempo. La marca de tiempo es información exógena: desde 2025 el archivo omite barras, y el hueco hace que la creencia olvide y que el horizonte se mida en horas. Entre dos épocas de decisión llega la secuencia W de todas las barras de la operación.

## 5. Función de transición

$$S_{\tau_{n+1}} = S^M(S_{\tau_n},\ x_{\tau_n},\ W_{\tau_n+1}, \dots, W_{\tau_{n+1}})$$

Si x = 0 (esperar): se avanza una fila, m aumenta en 1, V no cambia, e I y B se actualizan con la nueva barra.

Si x = 1 o x = 2 (lado s = +1 o -1), en `_simular_operacion`:

1. Entrada en la apertura de la barra siguiente: p^e = o_{t+1}. Niveles de stop y take-profit:

$$p^{stop} = p^e(1 - s\cdot 0.02),\qquad p^{take} = p^e(1 + s\cdot 0.04)$$

2. Se recorren las barras desde la entrada. La operación se cierra en la primera barra k en la que ocurre alguno de estos eventos, en este orden:
   - la barra abre más allá del stop o del take-profit (a partir de la segunda barra): se llena en esa apertura;
   - el mínimo (largo) o el máximo (corto) toca el stop: se llena exactamente en p^stop;
   - el extremo favorable toca el take-profit: se llena en p^take;
   - se llega a la última barra cuya apertura cae dentro de las 24 horas que empiezan en la entrada: se cierra al cierre de esa barra.
3. Ambigüedad intrabarra. Si en la misma barra se tocan stop y take-profit, solo con OHLC no se sabe qué fue primero. Supuesto: el stop se ejecuta primero (`stop_primero = True`). En el train del fold 1 eso afecta a 0.21% de las operaciones largas y 0.15% de las cortas abiertas en cada barra; bajo el supuesto contrario el P&L neto medio por operación cambia en +0.01 puntos porcentuales (`parametros_train.csv`, columnas `pct_ambiguas` y `cambio_neto_take_primero`). La sensibilidad con el agente entrenado va en la sección de resultados.
4. Contabilidad (`pnl_operacion`): con u = V/p^e unidades,

$$\text{bruto} = s\,u\,(p^{s} - p^e),\qquad \text{costos} = 0.00125\,u\,(p^e + p^s),\qquad V_{\tau_{n+1}} = V_{\tau_n} + \text{bruto} - \text{costos}$$

5. Se actualizan el pico V̄ = max(V̄, V), m = 0 y la fila actual pasa a ser la barra de salida; I y B se calculan con las barras hasta ahí.

El horizonte se mide en horas de calendario y no en filas (corrección respecto del esqueleto). Gian encontró que en 2025 el 67.9% de las ventanas de 24 filas dura más de 24 horas y en 2026 el 100%. Con horas, una operación nunca dura más de 24 horas de mercado aunque el archivo omita barras. Lo prueba `test_horizonte_en_horas_con_hueco`.

Fin del episodio. El episodio termina (`terminated`) si V cae a la mitad del capital inicial (`fraccion_ruina = 0.5`) y se trunca (`truncated`) al llegar al final de la ventana. SB3 distingue los dos casos: en la truncación hace bootstrap con el valor del estado siguiente, en la ruina no. El corte por ruina solo se usa en el entrenamiento. En validación y prueba se desactiva (`fraccion_ruina = 0`), porque con el corte la validación del fold 1 terminaba exactamente en -50% para el DQN, siempre largo y el aleatorio, y los tres le "ganaban" a comprar y mantener (-64.7%) por unos 14 puntos sin mérito propio.

Episodio de entrenamiento: una ventana de 30 días (720 barras) con inicio aleatorio dentro del train, y el capital reiniciado en 10,000 al empezar cada episodio. En validación y prueba el episodio es el año completo. La justificación y lo que se pierde están en la sección de parámetros.

## 6. Función de contribución

La contribución se paga al cierre de cada operación y usa la trayectoria de la posición (`crecimiento_log_drawdown` en `reward.py`, con λ = 2 elegido en validación):

$$C(S_{\tau_n}, x_{\tau_n}, W) = \log\frac{V_{\tau_{n+1}}}{V_{\tau_n}} - \lambda\,\max\big(0,\ DD^{peor}_n - DD_{\tau_n}\big)$$

donde DD es el drawdown de la cuenta frente a su pico y DD^peor es el peor drawdown valuado a mercado durante la operación. Los costos de 0.125% por lado ya están dentro de V. Esperar paga 0. La comparación con la contribución terminal pura (λ = 0) y los modos de falla están en la sección de contribución.

## 7. Función objetivo

$$\max_{\pi}\ E\left[\sum_{n=0}^{N} \gamma^{\,n}\, C\big(S_{\tau_n},\ X^{\pi}(S_{\tau_n}),\ W\big)\ \Big|\ S_0\right]$$

La política X^π es la red del DQN (o PPO) evaluada de forma determinista. En la clasificación de la sesión 11, el DQN es una política VFA: aproxima el valor Q(S, x) y actúa de forma voraz. PPO, el segundo algoritmo, es una PFA: la red mapea el estado directamente a la acción. La contribución terminal corresponde al criterio acumulado de la lámina 13; la alternativa con penalización por drawdown es el criterio ajustado por riesgo de esa misma lámina. Sin descuento (γ = 1), maximizar la suma esperada de log-crecimientos equivale a maximizar el log del capital final, el criterio de Kelly.

Descuento por transición y no por hora. SB3 aplica γ = 0.99 por transición del replay buffer, y en un problema semi-Markov la forma consistente sería γ elevado a la duración real de la transición. Lo declaramos como limitación y su efecto tiene dirección: esperar 24 horas son 24 transiciones (0.99^24 = 0.79), mientras que una operación de 24 horas es una sola (0.99). El descuento abarata estar en posición frente a estar plano. Con γ = 0.99 el horizonte efectivo es de 100 transiciones, unos 4 días si el agente espera y unos 59 días si opera todo el tiempo (con 14.2 horas de duración media por operación en el train del fold 1). La consecuencia esperada es un agente sesgado a operar de más, que es justo lo que los costos castigan. SB3 no permite descontar por duración sin modificar el algoritmo; la alternativa rechazada fue escribir un buffer propio, porque el enunciado no evalúa la implementación del algoritmo.
