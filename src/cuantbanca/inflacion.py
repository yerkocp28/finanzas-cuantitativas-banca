"""Inflación implícita, UF forward y descalce en UF de los bancos.

Con una curva de descuento en pesos y otra en UF, el mercado fija el valor de la
UF futura: UF(t) / UF(0) = DF_UF(t) / DF_pesos(t). La compensación inflacionaria
es esa variación expresada como tasa anual. Un banco con más activos que
pasivos en UF gana cuando la UF sube más de lo que el mercado descontaba, y
pierde cuando sube menos. Este módulo mide las tres piezas: lo que descuenta el
mercado, lo que efectivamente subió la UF y cuánto pesa en el resultado de cada
banco.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

__all__ = [
    "compensacion", "fecha_uf_conocida", "flujos_desde_acumulado", "posicion_neta_uf", "uf_forward",
    "variacion_uf", "variacion_uf_mensual",
]


def uf_forward(curva_nominal, curva_real, t):
    """UF a plazo t que se puede pactar hoy, como múltiplo de la UF de hoy."""
    return np.asarray(curva_real.factor(t)) / np.asarray(curva_nominal.factor(t))


def compensacion(curva_nominal, curva_real, t1: float, t2: float | None = None) -> float:
    """Compensación inflacionaria anual compuesta.

    Con un plazo, es la tasa spot entre hoy y t1. Con dos, es la forward entre t1
    y t2: la inflación que el mercado descuenta para ese tramo.
    """
    inicio, fin = (0.0, t1) if t2 is None else (t1, t2)
    acumulada = float(uf_forward(curva_nominal, curva_real, fin))
    if inicio > 0:
        acumulada /= float(uf_forward(curva_nominal, curva_real, inicio))
    return acumulada ** (1 / (fin - inicio)) - 1


def fecha_uf_conocida(fecha) -> pd.Timestamp:
    """Último día con UF ya publicada en una fecha.

    El Banco Central publica cada día 9 la UF hasta el 9 del mes siguiente, con el
    IPC del mes anterior. Desde el día 9, la UF se conoce hasta el 9 del mes
    siguiente; antes, solo hasta el 9 del mes en curso.
    """
    f = pd.Timestamp(fecha).normalize()
    base = f if f.day >= 9 else f - pd.DateOffset(months=1)
    return (base + pd.DateOffset(months=1)).replace(day=9)


def variacion_uf(uf: pd.Series, fechas, dias: int = 365) -> pd.Series:
    """Variación efectiva de la UF desde cada fecha hasta ``dias`` días corridos después.

    Es lo que paga un instrumento en UF a ese plazo. Las fechas cuya UF final aún
    no se publica quedan fuera.
    """
    uf = uf.dropna().sort_index()
    fechas = pd.DatetimeIndex(fechas)
    finales = fechas + pd.Timedelta(days=dias)
    validas = finales <= uf.index[-1]
    inicio = uf.reindex(fechas[validas], method="ffill").to_numpy()
    fin = uf.reindex(finales[validas], method="ffill").to_numpy()
    return pd.Series(fin / inicio - 1, index=fechas[validas], name=f"variacion_uf_{dias}d")


def variacion_uf_mensual(uf: pd.Series) -> pd.Series:
    """Variación de la UF entre el último día de cada mes y el del mes anterior.

    Es la variación que devengan en un mes contable los activos y pasivos en UF.
    El índice es el primer día del mes, como en las series mensuales del Banco Central.
    """
    fin_de_mes = uf.dropna().resample("ME").last()
    variacion = fin_de_mes.pct_change().dropna()
    variacion.index = variacion.index.to_period("M").to_timestamp()
    return variacion.rename("variacion_uf")


def flujos_desde_acumulado(acumulado: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Resultado de cada mes a partir de resultados acumulados en el año.

    Los estados de resultados se publican acumulados desde enero: el flujo de
    enero es su valor y el de cada mes siguiente, la diferencia con el anterior.
    Un mes sin dato deja sin flujo a ese mes y al siguiente.
    """
    meses = pd.date_range(acumulado.index.min(), acumulado.index.max(), freq="MS")
    completo = acumulado.reindex(meses)
    flujos = completo.diff()
    enero = meses.month == 1
    flujos.loc[enero] = completo.loc[enero]
    return flujos.reindex(acumulado.index)


def posicion_neta_uf(margen_mensual: pd.Series, activos: pd.Series, variacion_uf_mes: pd.Series,
                     tpm: pd.Series | None = None, desde=None, hasta=None) -> dict[str, float]:
    """Posición neta en UF implícita en el margen, como fracción de los activos.

    El margen de intereses y reajustes de un mes tiene dos partes. Los reajustes
    son la posición neta en UF por la variación de la UF del mes. Los intereses
    se devengan día a día y cambian lentamente. La regresión

        margen / activos del mes anterior = a · días/365 + b · variación UF + c · TPM · días/365

    separa ambas: b es la posición neta en UF sobre activos. Los errores estándar
    son robustos a autocorrelación y heterocedasticidad.
    """
    datos = pd.concat({"margen": margen_mensual, "activos": activos.shift(1), "uf": variacion_uf_mes}, axis=1)
    if tpm is not None:
        datos["tpm"] = tpm / 100
    datos = datos.loc[desde:hasta].dropna()
    dias = datos.index.days_in_month.to_numpy() / 365
    y = datos["margen"] / datos["activos"]
    x = pd.DataFrame({"dias": dias, "variacion_uf": datos["uf"]}, index=datos.index)
    if tpm is not None:
        x["tpm_dias"] = datos["tpm"] * dias
    ajuste = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    # El modelo no tiene constante; el R² se calcula centrado para que sea comparable.
    r2 = 1 - float(np.sum(ajuste.resid**2)) / float(np.sum((y - y.mean()) ** 2))
    return {
        "posicion_activos": float(ajuste.params["variacion_uf"]),
        "error_estandar": float(ajuste.bse["variacion_uf"]),
        "r2": r2,
        "meses": int(ajuste.nobs),
    }
