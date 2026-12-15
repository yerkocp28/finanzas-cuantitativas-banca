# Capital por riesgo de mercado: norma chilena, FRTB estándar y Expected Shortfall

Dos notebooks sobre cuánto capital consume la cartera de negociación de una tesorería chilena. Se compara la norma que hoy aplica la CMF, el método estándar de la revisión fundamental de la cartera de negociación (FRTB) de Basilea y un modelo interno con Expected Shortfall. Los tres cálculos están en `cuantbanca.capital`:

- El modelo estándar simplificado del Capítulo 21-7 de la RAN, con la Circular 2.378 de septiembre de 2026, que agregó el método de duración.
- El método de sensibilidades, el cargo por incumplimiento y el riesgo residual de FRTB (capítulos MAR21 a MAR23).
- El ES con horizontes de liquidez y período de estrés (MAR33), con un motor de escenarios que revaloriza la cartera sin reconstruir curvas.

Las pruebas reproducen los dos ejemplos resueltos del informe normativo de la CMF y las tablas de correlación de Basilea. También comprueban que el motor de escenarios coincide con la revaluación completa.

## 05/01. La norma chilena frente al FRTB estándar

[Abrir el notebook](01_metodo_estandar.ipynb)

**Pregunta.** ¿Cuánto capital consume la cartera de tesorería con la norma vigente de la CMF, y cuánto consumiría con el método estándar de FRTB? ¿De dónde sale la diferencia?

**Método.**

- **Cartera:** la del proyecto 03, pactada a precios de mercado al 4 de diciembre de 2026, más una opción de dólar vendida a un importador. El depósito a plazo sale porque pertenece al libro de banca.
- **Norma chilena:** escalera de trece bandas en pesos, UF y moneda extranjera, por vencimiento y por duración; riesgo específico, moneda extranjera y opciones por delta-plus. Antes se reproducen los ejemplos de la CMF: APRM de 68,38 y 2.079,63.
- **FRTB estándar:**
  - Sensibilidades a los plazos prescritos, agregadas con correlaciones en tres escenarios.
  - La UF como tasa nominal en pesos más un factor de inflación; el spread de los bonos del Fisco como riesgo soberano.
  - Vega y curvatura de la opción, cargo por incumplimiento y riesgo residual.
- **Para entender la diferencia:** el capital por plazo de un flujo, el valor de cubrir un bono con swaps, un libro de derivados de clientes calzado y las discreciones nacionales.

**Conclusiones.**

- Con FRTB, la cartera necesitaría 12.668 millones de capital, 2,5 veces los 5.160 de la norma chilena, o 2,1 veces con ponderador cero para el incumplimiento soberano. El riesgo de tasa es parecido con ambos métodos. La brecha viene de lo que la CMF no cobra, el spread y el incumplimiento de los bonos del Fisco (61% de la diferencia), y del dólar, que FRTB pondera al 15% y la CMF al 8% (24%).
- La UF es el punto más sensible de una eventual adopción de FRTB. Al descomponer la tasa real en nominal e inflación con 40% de correlación, un flujo en UF a 10 años consume 11,7% de su valor con FRTB, casi cuatro veces el 3,0% del método de vencimiento.
- El método de vencimiento crea posiciones que no son riesgo y omite riesgo que sí existe:
  - Crea: las patas cámara pagan como bonos a 6 meses y las patas de un forward no se compensan entre monedas.
  - Omite: los flujos largos de cupón bajo pagan la mitad o menos que con FRTB, porque la CMF usa una sola tabla de bandas.
- En un libro de swaps de clientes cubierto, con un DV01 casi nulo, la norma chilena cobra 457 millones por vencimiento y 181 por duración, frente a 29 con FRTB. Los ajustes vertical y horizontal son tres cuartos del capital. Por eso la industria pidió el método de duración, que aun así premia cubrir de más por cómo trata la pata cámara.

![Capital por norma y por clase de riesgo](figuras/capital_comparacion.png)

![Capital por plazo de un flujo](figuras/capital_ponderador_plazo.png)

## 05/02. Expected Shortfall de modelos internos frente al método estándar

[Abrir el notebook](02_expected_shortfall.ipynb)

**Pregunta.** ¿Cuánto capital pediría un modelo interno de FRTB para la cartera, cómo habría cambiado desde 2010 y en qué se diferencia del método estándar y de la norma chilena?

**Método.**

- Curvas cero diarias en pesos, UF y dólares desde 2008, con 23 factores de riesgo, y revaluación completa de la cartera ante cada cambio de diez días observado.
- ES al 97,5% a diez días con horizontes de liquidez, período de estrés buscado con el conjunto reducido de factores y restricción por clase de riesgo.
- Recargo por la volatilidad del peso, que no es modelable, y cargo por incumplimiento de modelo interno.
- Backtesting del VaR al 99% y al 97,5% desde 2010, con el multiplicador que resulta, y el capital mes a mes con la norma chilena, el FRTB estándar y el modelo interno.

**Conclusiones.**

- Los horizontes de liquidez suben el ES de hoy 52% y la calibración al estrés lo multiplica por 2,6. El período de estrés de esta cartera es local: de octubre de 2021 a octubre de 2022, con retiros de fondos de pensiones, inflación de 14%, alza de tasas y el dólar sobre 1.000 pesos. Pesa más que la crisis de 2008.
- El modelo interno no ahorra capital aquí. Pidió más que el estándar en 99% de los meses desde 2010, 15% más en promedio, por el multiplicador y la calibración al estrés. Una cartera de riesgos direccionales en pocos factores no gana con un modelo interno.
- Sin calibrar al estrés, el capital del modelo habría oscilado entre 2.800 y 13.200 millones, con su mínimo justo antes de las crisis. La calibración al estrés lo estabiliza.
- El VaR histórico tuvo 61 excepciones al 99% frente a 42 esperadas, agrupadas en las crisis. La mesa habría conservado el modelo, pero con el multiplicador sobre 1,5 un tercio del tiempo.
- El cargo por incumplimiento de modelo interno es cero mientras la probabilidad de incumplimiento del soberano sea menor que 0,1%. Si la supera, salta a la pérdida completa: es un efecto precipicio. El estándar cobra 2.067 millones.

![Período de estrés](figuras/es_periodo_estres.png)

![Capital en el tiempo](figuras/es_capital_tiempo.png)
