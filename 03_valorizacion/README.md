# Valorización y explicación del resultado

## 03. Valorización de la cartera de tesorería y explicación del resultado

[Abrir el notebook](01_valorizacion_y_resultado.ipynb)

**Pregunta.** ¿Por qué la cartera de tesorería ganó o perdió cada día, y alcanzan sus sensibilidades para explicarlo, como exige la prueba de atribución de resultados de FRTB?

**Método.**

- Cartera ilustrativa pactada a precios de mercado el 1 de diciembre de 2025, en dos mesas:
  - **Mesa de tasas:** bono BCP a 5 años, bono BTU a 10 años, swap cámara pagando tasa fija, swap UF-cámara pagando UF y depósito a plazo a 360 días.
  - **Mesa de monedas:** forward de venta de dólares a un año.
- Valorización diaria durante un año con las curvas cero en pesos, UF y dólares, y un spread por bono calibrado a su tasa de mercado.
- Explicación de cada día en paso del tiempo, reajuste de la UF y movimientos de mercado, con sensibilidades a cada nodo de cada curva, a los spreads y al dólar.
- Prueba de atribución de resultados de FRTB (correlación de Spearman y Kolmogorov-Smirnov) para tres modelos de riesgo, por mesa.
- Hessiano completo de los bonos, para entender por qué la gamma diagonal no mejora la explicación.
- VaR y ES históricos del resultado diario, con las funciones de `dsaplicado`.

**Conclusiones.**

- La cartera ganó 159 millones en el año. El devengo y la UF aportaron 3.500 millones, la curva en UF restó 1.900 millones, los spreads sumaron 1.200 millones y el forward perdió 2.100 millones por el alza del dólar.
- Las sensibilidades por nodo explican el resultado con un residuo de 17 millones en el año y quedan en zona verde.
- Un modelo de duración paralela queda en zona ámbar en la mesa de tasas y atribuye mal 537 millones, porque la curva en UF subió más a 10 que a 5 años.
- La gamma diagonal empeora la explicación porque ignora la convexidad cruzada entre la curva y el spread; con el hessiano completo, el error desaparece.
- Con las dos mesas juntas, el dólar oculta la debilidad del modelo paralelo. Por eso la prueba se aplica por mesa.

![Resultado acumulado por componente](figuras/resultado_acumulado.png)

![Prueba de atribución en la mesa de tasas](figuras/atribucion_pla.png)
