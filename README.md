# Finanzas cuantitativas para banca

Proyectos de finanzas cuantitativas con datos públicos de Chile, pensados desde la tesorería y la gestión de riesgos de un banco.

El hilo conductor es una cartera de tesorería: primero la curva con que se valoriza, después el valor y sus sensibilidades, la dinámica conjunta de tasas, monedas y volatilidad, y luego el capital, la liquidez y las pruebas de tensión. Cada proyecto responde una pregunta concreta, usa datos reproducibles y termina con conclusiones y limitaciones explícitas. Las funciones viven en el paquete `cuantbanca`, con pruebas automáticas contra referencias independientes.

## Proyectos

| # | Proyecto | Estado | Pregunta |
|---|---|---|---|
| 01 | [Curvas de descuento en pesos, UF y dólares](01_curvas/01_curvas_de_descuento.ipynb) | Listo | ¿Con qué curva se valoriza y cuánto cambia el valor según cómo se construya? |
| 02 | [Inflación implícita y descalce en UF](02_inflacion/01_inflacion_y_descalce_uf.ipynb) | Listo | ¿Cuánta inflación descuenta el mercado y cuánto gana o pierde un banco por su posición en UF? |
| 03 | [Valorización de la cartera y explicación del resultado](03_valorizacion/01_valorizacion_y_resultado.ipynb) | Listo | ¿Por qué la cartera de tesorería ganó o perdió hoy? |
| 04 | [Econometría de mercado: VAR estructural, VECM y GARCH](04_econometria/README.md) | Listo | ¿Cómo se transmiten los shocks de la TPM y del Tesoro a la curva y al peso, y cómo cambia su riesgo conjunto? |
| 05 | [Capital por riesgo de mercado: norma chilena, FRTB estándar y ES](05_capital/README.md) | Listo | ¿Cuánto capital consume la cartera de negociación, y cuánto cambiaría con FRTB? |
| 06 | La opción de prepago hipotecario | Planificado | ¿Cuánto vale la opción de prepago que el banco entrega al deudor? |
| 07 | Liquidez: LCR, NSFR y días de supervivencia | Planificado | ¿Cuántos días resiste un banco una fuga de depósitos? |
| 08 | Probabilidad de incumplimiento implícita en las acciones de los bancos | Planificado | ¿Qué riesgo de crédito implican los precios de mercado? |
| 09 | Prueba de tensión macro del sistema bancario | Planificado | ¿Qué le pasa al capital de los bancos en una recesión? |

## Resultados destacados

**Curvas de descuento.** Una tasa swap no es una tasa cero: usarla como tal sobrevalora un bono a 10 años en 2%. La interpolación entre plazos cotizados también es un modelo. Con las mismas cotizaciones, la tasa de un swap a 7 años cambia hasta 6 puntos base según el método, y desde 2008 la diferencia mediana fue de 7 puntos base, con máximos de 25. Las curvas coinciden con QuantLib, siguen la compensación inflacionaria del Banco Central y reproducen la curva del Tesoro de la Reserva Federal.

![Forwards según el método de interpolación](01_curvas/figuras/interpolacion_forwards.png)

**Inflación y descalce en UF.** El mercado descuenta 3,35% de inflación para el próximo año, y su compensación fue el mejor pronóstico de la UF a un año desde 2009, aunque sin diferencias significativas con la encuesta del Banco Central. Con los estados financieros por banco, el margen revela una posición neta en UF de cerca de 5% de los activos del sistema: cada punto de inflación no anticipada mueve su ROE en 0,55 puntos, y en Banco de Chile y Consorcio, en más de 1.

![Posición neta en UF por banco](02_inflacion/figuras/descalce_bancos.png)

**Valorización y explicación del resultado.** Una cartera de tesorería con bonos, swaps, un depósito y un forward de dólar, valorizada cada día durante un año. Las sensibilidades a cada nodo de las curvas explican el resultado con un residuo de 17 millones en el año y pasan la prueba de atribución de FRTB en zona verde. Un modelo de duración paralela queda en zona ámbar, y la gamma diagonal empeora la explicación porque ignora la convexidad cruzada entre la curva y el spread de los bonos.

![Prueba de atribución en la mesa de tasas](03_valorizacion/figuras/atribucion_pla.png)

**Econometría de mercado.** Tres notebooks:

- **VAR estructural.** Un alza de 25 pb de la TPM sube el swap a 2 años 27 pb en tres meses y aplana la curva, y el mercado anticipa a la TPM y no al revés. La tasa larga es en buena parte global: el Tesoro de EE.UU. explica 40% de su sorpresa mensual y la mitad de su alza desde 2019.
- **VECM.** En el largo plazo, el swap a 10 años sube 0,43 puntos por cada punto de la TPM, y es la TPM la que corrige hacia lo que anticipa el swap a 2 años.
- **GARCH y DCC.** Con los datos diarios alineados al día de mercado, la correlación entre el swap local y el Tesoro subió de 0,35 a 0,6 desde 2023. En el VaR al 99% de una cartera de tesorería, solo el DCC-GARCH pasa el backtesting desde 2015; la simulación histórica y la EWMA fallan.

![Correlaciones dinámicas entre el dólar, el cobre y las tasas](04_econometria/figuras/garch_correlaciones.png)

**Capital por riesgo de mercado.** Dos notebooks:

- **Norma chilena frente al FRTB estándar.** El cálculo del Capítulo 21-7 de la CMF reproduce los ejemplos resueltos del regulador. Con el método estándar de FRTB, la cartera de tesorería necesitaría 2,5 veces el capital actual: la brecha está en el spread y el incumplimiento de los bonos del Fisco, que la norma chilena no cobra, y en el ponderador del dólar. Un flujo en UF a 10 años consumiría casi cuatro veces más.
- **Expected Shortfall de modelos internos.** El período de estrés de la cartera es local, de octubre de 2021 a octubre de 2022, y no la crisis de 2008. Calibrado a ese año y con el multiplicador, el modelo interno pidió más capital que el estándar en 99% de los meses desde 2010.

![Capital por norma y por clase de riesgo](05_capital/figuras/capital_comparacion.png)

## Estructura

```
├── 01_curvas/            curvas de descuento: notebook, figuras y resumen
├── 02_inflacion/         inflación implícita y descalce en UF de los bancos
├── 03_valorizacion/      valorización diaria de una cartera de tesorería y explicación del resultado
├── 04_econometria/       VAR estructural, VECM de la curva y GARCH con correlación dinámica
├── 05_capital/           capital por riesgo de mercado: norma chilena, FRTB estándar y Expected Shortfall
├── src/cuantbanca/       paquete compartido
│   ├── calendario.py     feriados de Chile, días hábiles, calendario de pagos, UF diaria e índice cámara
│   ├── curvas.py         bootstrapping, interpolación, swap cámara, bonos del Tesoro y Nelson-Siegel-Svensson
│   ├── inflacion.py      compensación inflacionaria, UF forward, flujos mensuales y posición neta en UF
│   ├── cartera.py        posiciones, opciones de dólar, mercado, sensibilidades, explicación diaria y prueba de atribución
│   ├── econometria.py    VAR estructural, restricciones de signo, Johansen, DCC y VaR de cartera
│   ├── capital.py        norma de la CMF, FRTB estándar, Expected Shortfall y motor de escenarios históricos
│   └── datos.py          descarga y caché del Banco Central, FRED y la Reserva Federal
├── tests/                pruebas contra QuantLib, el Banco Central y la Reserva Federal
└── datos/                datos públicos en caché y curvas cero diarias derivadas, para reproducir los resultados
```

## Cómo reproducir

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                           # pruebas del paquete
jupyter lab                      # abrir los notebooks
```

Los notebooks leen los datos desde `datos/`, así que entregan los mismos resultados sin conexión. Para actualizarlos, cada función de carga de `cuantbanca.datos` acepta `actualizar=True`. Los datos del Banco Central requieren su token gratuito en la variable de entorno `BCCH_TOKEN` o en un archivo `.env` en la raíz, con la línea `BCCH_TOKEN=...`. Ese archivo está excluido de git.

## Validación

Cada pieza se compara con una referencia que no comparte código con este repositorio:

- **QuantLib.** Las curvas coinciden con las de QuantLib en cada día hasta el último vencimiento, para las tres interpolaciones y en pesos y UF. Los calendarios de pagos coinciden con `ql.Schedule`.
- **Banco Central de Chile.** La UF diaria calculada desde el IPC reproduce exactamente la UF publicada.
- **Reserva Federal.** La forma de Svensson reproduce las tasas cero que publica la Reserva Federal desde sus parámetros.
- **Data_Science_Aplicado.** Con flujos en los nodos, el bootstrapping coincide con `bootstrap_par` del paquete `dsaplicado`.
- **statsmodels y arch.** Las respuestas al impulso, la descomposición de varianza y el procedimiento de Johansen coinciden con statsmodels, y la recursión GARCH coincide con `arch`.
- **Tablas publicadas y datos simulados.** Los valores críticos simulados de la prueba de Johansen reproducen la tabla de MacKinnon, Haug y Michelis (1999). El DCC recupera sus parámetros en datos simulados, y el VaR fuera de muestra no cambia si se altera el dato del mismo día.
- **CMF y Comité de Basilea.** El cálculo del capital por la norma chilena reproduce los dos ejemplos resueltos del informe normativo de la Circular 2.378 de la CMF. Las correlaciones de FRTB reproducen la tabla 2 de MAR21. El motor de escenarios coincide con la revaluación completa de la cartera, y la opción de dólar cumple la paridad put-call.

QuantLib se usa solo como referencia en las pruebas y en la validación del notebook. Los cálculos son propios, salvo la estimación base de los VAR, VECM y GARCH, que usa statsmodels y arch.

## Fuentes de datos

- **Base de Datos Estadísticos del Banco Central de Chile.** Tasas swap promedio cámara en pesos y en UF, compensación inflacionaria forward, TPM, tasa interbancaria, UF diaria, IPC, Encuesta de Expectativas Económicas, dólar observado, precio del cobre, tasas de mercado secundario de bonos en pesos y en UF, y estados financieros mensuales por banco con datos de la CMF.
- **FRED.** Rendimientos par a plazo constante del Tesoro de EE.UU., de la Reserva Federal de St. Louis.
- **Reserva Federal.** Curva Svensson del Tesoro de Gürkaynak, Sack y Wright, publicada por su equipo de investigación.
- **Normas de capital.** [Capítulo 21-7 de la RAN de la CMF](https://www.cmfchile.cl/portal/normativa/624/articles-38827_doc_pdf.pdf), actualizado por la [Circular 2.378 de 2026](https://www.cmfchile.cl/normativa/cir_2378_2026.pdf), y [capítulos MAR del marco de Basilea](https://www.bis.org/committees/bcbs/basel-framework/standard/mar?allChapters=true) (MAR21 a MAR23, MAR32, MAR33 y MAR40).
- **Convenciones de mercado.** Fichas de swaps latinoamericanos de [CME](https://www.cmegroup.com/clearing/files/latin-american-swaps-detail.pdf) y manual de mercados emergentes de [Citi](https://citibank.com/icg/sa/flippingbook/2023/Emerging-Markets-Rates-and-Currencies-Handbook-2023/193).

## Relación con otros repositorios

Este repositorio reutiliza el paquete `dsaplicado` de [Data_Science_Aplicado](https://github.com/yerkocp28/Data_Science_Aplicado): sus clientes de las APIs del Banco Central y de FRED, su estilo gráfico y algunas funciones de tasas y del programa FRM. Se instala como dependencia, sin copiar código.

Las curvas y sensibilidades de aquí son la capa de mercado para los proyectos de riesgo anunciados en ese repositorio: validación de VaR y ES, IRRBB y ALM, riesgo de contraparte, riesgo de crédito bajo IFRS 9 y un laboratorio integrado de riesgo bancario.

## Licencia

Código bajo licencia MIT. Los datos pertenecen a sus respectivas fuentes.
