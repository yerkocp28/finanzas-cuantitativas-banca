# Econometría de mercado: VAR estructural, VECM y GARCH

Tres notebooks sobre cómo se transmiten los shocks entre la TPM, la curva swap en pesos, el dólar, el cobre y las tasas de EE.UU., y sobre cómo cambia su riesgo conjunto. Cada uno parte con la idea en cinco minutos, avanza paso a paso y termina con conclusiones y limitaciones explícitas. Las herramientas que statsmodels y arch no traen están en `cuantbanca.econometria`, con pruebas contra statsmodels, contra tablas publicadas y con datos simulados.

## 04/01. Transmisión de shocks a la curva y al peso: VAR estructural

[Abrir el notebook](01_var_estructural.ipynb)

**Pregunta.** Cuando sube la TPM o la tasa del Tesoro de EE.UU., ¿cuánto y durante cuánto tiempo se mueven la curva swap en pesos y el dólar? ¿Y qué explicó los grandes movimientos desde 2019?

**Método.**

- VAR mensual de 2010 a 2026 con el Tesoro a 10 años, el cobre, la TPM, los swaps cámara a 2 y 10 años y el dólar.
- Causalidad de Granger para contrastar el supuesto de economía pequeña y abierta.
- Identificación recursiva con el bloque externo primero, y por restricciones de signo dentro del bloque local (Rubio-Ramírez, Waggoner y Zha, 2010).
- Bandas por bootstrap de residuos, robustez a cinco especificaciones, descomposición de varianza e histórica.
- Escenario de tensión: el Tesoro a 10 años sube 100 pb.

**Conclusiones.**

- Un alza de 25 pb de la TPM sube el swap a 2 años 11 pb en el mes y 27 pb en tres meses, y el de 10 años mucho menos: la curva se aplana. Los swaps anticipan a la TPM y no al revés.
- El Tesoro explica 40% de la sorpresa mensual del swap a 10 años, con un traspaso de cerca de 70%. Desde 2019, la mitad del alza de la tasa larga vino de afuera.
- El dólar responde sobre todo al cobre, que explica 60% de su incertidumbre a dos años.
- La apreciación del peso tras un alza de la TPM, de 0,3% a 0,4% en un trimestre, depende del orden recursivo. Con restricciones de signo mínimas su signo queda indeterminado. Los efectos sobre las tasas son robustos.

![Respuesta a un alza de la TPM](figuras/var_shock_monetario.png)

![Descomposición histórica](figuras/var_descomposicion_historica.png)

## 04/02. Cointegración de la curva de tasas: VECM

[Abrir el notebook](02_vecm_curva.ipynb)

**Pregunta.** ¿Se mueven la TPM y los swaps a 2 y 10 años con relaciones de largo plazo estables? Cuando se separan, ¿quién corrige: el Banco Central o el mercado?

**Método.**

- Pruebas de raíz unitaria y una simulación de regresión espuria.
- Procedimiento de Johansen con la constante restringida al espacio de cointegración, programado y validado contra el VECM de statsmodels, con valores críticos simulados para el tamaño de la muestra.
- Prueba de razón de verosimilitud de la hipótesis de expectativas (Johansen y Juselius, 1990).
- Velocidades de ajuste, vida media de los desequilibrios y tendencia común.
- Pronóstico fuera de muestra desde 2016 frente a un VAR en diferencias y la caminata aleatoria, con la prueba de Diebold-Mariano.

**Conclusiones.**

- Las tres tasas comparten una tendencia y dos relaciones de largo plazo; la segunda es significativa al 10%.
- La hipótesis de expectativas pura se rechaza al 5%. En el equilibrio, el swap a 10 años sube 0,43 puntos por cada punto de la TPM: es la elasticidad que conviene usar en escenarios de largo plazo.
- La TPM es la tasa que más corrige, y lo hace hacia lo que anticipa el swap a 2 años: sube 37,5 pb por cada 100 pb en que el swap supera su equilibrio.
- El swap a 10 años lleva 77% de la tendencia común y casi no corrige. Por eso la caminata aleatoria es su mejor pronóstico, mientras el VECM reduce en 21% el error de la TPM a un año, aunque sin significancia estadística.

![Velocidades de ajuste](figuras/vecm_ajuste.png)

![Pronóstico fuera de muestra](figuras/vecm_pronostico.png)

## 04/03. Volatilidad y correlación dinámica: GARCH, DCC y el VaR de la tesorería

[Abrir el notebook](03_garch_dcc_var.ipynb)

**Pregunta.** ¿Cuánto cambian la volatilidad y las correlaciones del dólar, el cobre y las tasas local y externa? ¿Mide mejor el riesgo de una cartera de tesorería un modelo que las deja cambiar?

**Método.**

- Datos diarios de 2012 a 2026 alineados a un mismo día de mercado, porque el dólar observado y el cobre de la base del Banco Central llegan con desfase.
- GARCH(1,1) y GJR-GARCH con innovaciones t para cada factor, con curvas de impacto de noticias.
- DCC(1,1) de Engle (2002), estimado en dos etapas y comparado con la EWMA de RiskMetrics y la correlación móvil.
- VaR al 99% de una cartera con un bono del Tesoro, un forward de dólar y un swap cámara, fuera de muestra desde 2015 con reestimación anual, por simulación histórica, EWMA, GARCH con correlación constante y DCC-GARCH.
- Pruebas de Kupiec, Christoffersen y semáforo de Basilea con las funciones de `dsaplicado`.

**Conclusiones.**

- Sin alinear los datos, la correlación diaria entre el peso y el cobre se mide en un tercio de su valor: −0,13 en vez de −0,36.
- La volatilidad del dólar y del swap a 10 años es muy persistente, y las alzas del dólar y de la tasa la suben más que las bajas.
- La correlación del swap a 10 años con el Tesoro subió de cerca de 0,35 a 0,6 desde 2023, y el peso se ató más al cobre.
- Solo el DCC-GARCH pasa el backtesting: 37 excepciones frente a 29 esperadas. La simulación histórica y la EWMA fallan con 49 y 48.
- Desde 2023, la correlación constante sobreestima la diversificación en unos tres puntos. Y ningún VaR normal captura el tamaño de las pérdidas extremas: en los días de excepción la pérdida promedio supera al VaR en un tercio.

![Correlaciones dinámicas](figuras/garch_correlaciones.png)

![Backtesting del VaR](figuras/garch_var_backtest.png)
