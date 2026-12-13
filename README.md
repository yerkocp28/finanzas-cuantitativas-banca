# Finanzas cuantitativas para banca

Proyectos de finanzas cuantitativas con datos públicos de Chile, pensados desde la tesorería y la gestión de riesgos de un banco.

El hilo conductor es una cartera de tesorería: primero la curva con que se valoriza, después el valor y sus sensibilidades, luego el capital, la liquidez y las pruebas de tensión. Cada proyecto responde una pregunta concreta, usa datos reproducibles y termina con conclusiones y limitaciones explícitas. Las funciones viven en el paquete `cuantbanca`, con pruebas automáticas contra referencias independientes.

## Proyectos

| # | Proyecto | Estado | Pregunta |
|---|---|---|---|
| 01 | [Curvas de descuento en pesos, UF y dólares](01_curvas/01_curvas_de_descuento.ipynb) | Listo | ¿Con qué curva se valoriza y cuánto cambia el valor según cómo se construya? |
| 02 | [Inflación implícita y descalce en UF](02_inflacion/01_inflacion_y_descalce_uf.ipynb) | Listo | ¿Cuánta inflación descuenta el mercado y cuánto gana o pierde un banco por su posición en UF? |
| 03 | [Valorización de la cartera y explicación del resultado](03_valorizacion/01_valorizacion_y_resultado.ipynb) | Listo | ¿Por qué la cartera de tesorería ganó o perdió hoy? |
| 04 | Capital por riesgo de mercado: FRTB estándar frente a ES | Planificado | ¿Cuánto capital consume la cartera de negociación? |
| 05 | La opción de prepago hipotecario | Planificado | ¿Cuánto vale la opción de prepago que el banco entrega al deudor? |
| 06 | Liquidez: LCR, NSFR y días de supervivencia | Planificado | ¿Cuántos días resiste un banco una fuga de depósitos? |
| 07 | Probabilidad de incumplimiento implícita en las acciones de los bancos | Planificado | ¿Qué riesgo de crédito implican los precios de mercado? |
| 08 | Prueba de tensión macro del sistema bancario | Planificado | ¿Qué le pasa al capital de los bancos en una recesión? |

## Resultados destacados

**Curvas de descuento.** Una tasa swap no es una tasa cero: usarla como tal sobrevalora un bono a 10 años en 2%. La interpolación entre plazos cotizados también es un modelo. Con las mismas cotizaciones, la tasa de un swap a 7 años cambia hasta 6 puntos base según el método, y desde 2008 la diferencia mediana fue de 7 puntos base, con máximos de 25. Las curvas coinciden con QuantLib, siguen la compensación inflacionaria del Banco Central y reproducen la curva del Tesoro de la Reserva Federal.

![Forwards según el método de interpolación](01_curvas/figuras/interpolacion_forwards.png)

**Inflación y descalce en UF.** El mercado descuenta 3,35% de inflación para el próximo año, y su compensación fue el mejor pronóstico de la UF a un año desde 2009, aunque sin diferencias significativas con la encuesta del Banco Central. Con los estados financieros por banco, el margen revela una posición neta en UF de cerca de 5% de los activos del sistema: cada punto de inflación no anticipada mueve su ROE en 0,55 puntos, y en Banco de Chile y Consorcio, en más de 1.

![Posición neta en UF por banco](02_inflacion/figuras/descalce_bancos.png)

**Valorización y explicación del resultado.** Una cartera de tesorería con bonos, swaps, un depósito y un forward de dólar, valorizada cada día durante un año. Las sensibilidades a cada nodo de las curvas explican el resultado con un residuo de 17 millones en el año y pasan la prueba de atribución de FRTB en zona verde. Un modelo de duración paralela queda en zona ámbar, y la gamma diagonal empeora la explicación porque ignora la convexidad cruzada entre la curva y el spread de los bonos.

![Prueba de atribución en la mesa de tasas](03_valorizacion/figuras/atribucion_pla.png)

## Estructura

```
├── 01_curvas/            curvas de descuento: notebook, figuras y resumen
├── 02_inflacion/         inflación implícita y descalce en UF de los bancos
├── 03_valorizacion/      valorización diaria de una cartera de tesorería y explicación del resultado
├── src/cuantbanca/       paquete compartido
│   ├── calendario.py     feriados de Chile, días hábiles, calendario de pagos, UF diaria e índice cámara
│   ├── curvas.py         bootstrapping, interpolación, swap cámara, bonos del Tesoro y Nelson-Siegel-Svensson
│   ├── inflacion.py      compensación inflacionaria, UF forward, flujos mensuales y posición neta en UF
│   ├── cartera.py        posiciones, mercado, sensibilidades, hessiano, explicación diaria y prueba de atribución
│   └── datos.py          descarga y caché del Banco Central, FRED y la Reserva Federal
├── tests/                pruebas contra QuantLib, el Banco Central y la Reserva Federal
└── datos/                datos públicos en caché para reproducir los resultados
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

QuantLib se usa solo como referencia en las pruebas y en la validación del notebook. Los cálculos son propios.

## Fuentes de datos

- **Base de Datos Estadísticos del Banco Central de Chile.** Tasas swap promedio cámara en pesos y en UF, compensación inflacionaria forward, TPM, tasa interbancaria, UF diaria, IPC, Encuesta de Expectativas Económicas, dólar observado, tasas de mercado secundario de bonos en pesos y en UF, y estados financieros mensuales por banco con datos de la CMF.
- **FRED.** Rendimientos par a plazo constante del Tesoro de EE.UU., de la Reserva Federal de St. Louis.
- **Reserva Federal.** Curva Svensson del Tesoro de Gürkaynak, Sack y Wright, publicada por su equipo de investigación.
- **Convenciones de mercado.** Fichas de swaps latinoamericanos de [CME](https://www.cmegroup.com/clearing/files/latin-american-swaps-detail.pdf) y manual de mercados emergentes de [Citi](https://citibank.com/icg/sa/flippingbook/2023/Emerging-Markets-Rates-and-Currencies-Handbook-2023/193).

## Relación con otros repositorios

Este repositorio reutiliza el paquete `dsaplicado` de [Data_Science_Aplicado](https://github.com/yerkocp28/Data_Science_Aplicado): sus clientes de las APIs del Banco Central y de FRED, su estilo gráfico y algunas funciones de tasas y del programa FRM. Se instala como dependencia, sin copiar código.

Las curvas y sensibilidades de aquí son la capa de mercado para los proyectos de riesgo anunciados en ese repositorio: validación de VaR y ES, IRRBB y ALM, riesgo de contraparte, riesgo de crédito bajo IFRS 9 y un laboratorio integrado de riesgo bancario.

## Licencia

Código bajo licencia MIT. Los datos pertenecen a sus respectivas fuentes.
