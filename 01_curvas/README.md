# Curvas de descuento

## 01. Curvas de descuento en pesos, UF y dólares

[Abrir el notebook](01_curvas_de_descuento.ipynb)

**Pregunta.** ¿Con qué curva valoriza hoy la tesorería de un banco chileno, y cuánto cambia el valor de sus posiciones según cómo se construya esa curva?

**Método.**

- Swap promedio cámara en pesos y en UF traducido a flujos con las convenciones del mercado: un pago hasta 18 meses, pagos semestrales después, base act/360 y días hábiles de Chile.
- Bootstrapping exacto, nodo a nodo, con tres interpolaciones: lineal en tasas cero, forward constante y spline cúbico natural.
- Riesgo de modelo de la interpolación al cierre de cada mes desde 2008.
- Trayectoria de tasa cámara implícita en la curva y comparación con la tasa efectivamente pagada, reconstruida con el índice cámara.
- Curva en UF, UF forward y compensación inflacionaria, comparada con la que publica el Banco Central.
- Ajustes de Nelson-Siegel y Svensson frente a la curva exacta.
- Curva del Tesoro de EE.UU. desde FRED, comparada con la curva Svensson de la Reserva Federal.

**Validación.** La curva coincide con QuantLib con diferencias menores a 3·10⁻¹² en el factor de descuento, sigue la compensación inflacionaria del Banco Central con correlaciones de 0,92 a 0,99, y la curva del Tesoro queda a 1 a 10 puntos base de la de la Reserva Federal en la mediana.

**Conclusiones.**

- Tratar las tasas swap como tasas cero sobrevalora un bono a 10 años en 2%. La base de días, la capitalización y el efecto cupón separan ambas tasas en 7 a 25 puntos base.
- La interpolación es riesgo de modelo. Con las mismas cotizaciones, la tasa de un swap a 7 años cambia 6 puntos base según el método, y desde 2008 la diferencia mediana es de 7 puntos base, con máximos de 25.
- La tasa swap a 360 días fue un pronóstico casi sin sesgo de la tasa cámara, pero falló en 2 puntos en el ciclo de alzas de 2021 y 2022.
- La compensación inflacionaria publicada se parece más a un cálculo con tasas swap que con curvas cero. Para valorizar se necesitan las curvas cero.
- Recomendación: forward constante para valorizar, por ser local y estable, y Svensson para modelar riesgo.

![Forwards según el método de interpolación](figuras/interpolacion_forwards.png)

![Riesgo de modelo desde 2008](figuras/riesgo_modelo_historia.png)
