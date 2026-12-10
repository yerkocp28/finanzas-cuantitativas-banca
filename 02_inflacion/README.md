# Inflación y descalce en UF

## 02. Inflación implícita y descalce en UF

[Abrir el notebook](01_inflacion_y_descalce_uf.ipynb)

**Pregunta.** ¿Cuánta inflación descuenta el mercado, qué tan buen pronóstico es, y cuánto ganan o pierden los bancos chilenos por su posición en UF cuando la inflación se desvía?

**Método.**

- Rezago de la UF frente al IPC, medido con 226 meses de datos.
- Compensación inflacionaria spot y forward desde las curvas cero en pesos y en UF del proyecto 01.
- Evaluación de la compensación a un año como pronóstico de la UF, frente a la Encuesta de Expectativas Económicas, la meta de 3% y la inflación pasada, con la prueba de Diebold-Mariano.
- Posición neta en UF de cada banco, estimada desde la reacción de su margen mensual a la variación de la UF, con los estados financieros por banco que publica el Banco Central.
- Resultado histórico de cubrir o no la posición del sistema con swaps en UF contra cámara.

**Conclusiones.**

- La UF de un mes refleja en 70% el IPC del mes anterior y en 30% el de dos meses antes.
- El mercado descuenta 3,35% de inflación para el próximo año y 3,72% para el siguiente.
- La compensación de los swaps fue el mejor pronóstico de la UF a un año, con un error de 2,3 puntos contra 2,5 de la encuesta y 2,8 de la meta, aunque sin diferencias significativas.
- El sistema bancario tiene una posición neta en UF de cerca de 5% de sus activos. Cada punto de inflación no anticipada mueve su ROE en 0,55 puntos. Banco de Chile y Consorcio tienen más del doble de exposición; Scotiabank está calzado.
- No cubrir la posición rindió en promedio 0,4 puntos de ROE al año entre 2008 y 2025, con una desviación de 1,3 puntos.

![Posición neta en UF por banco](figuras/descalce_bancos.png)

![Resultado de no cubrir la posición en UF](figuras/cobertura_sistema.png)
