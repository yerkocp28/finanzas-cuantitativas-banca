"""Calendario de Chile, conteo de días e índices de reajuste.

Un instrumento de tasa se pacta sobre fechas concretas: un swap a dos años paga
en días hábiles de Santiago y devenga intereses según una convención de conteo
de días. Este módulo reúne lo necesario para pasar de una fecha y un plazo a los
flujos de un instrumento:

- feriados nacionales y bancarios de Chile;
- ajuste de fechas a día hábil y calendario de pagos;
- fracciones de año según la convención de conteo de días;
- UF diaria a partir del IPC, e índice cámara promedio (ICP) a partir de la
  tasa interbancaria.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd
from dsaplicado.frm_avanzado import fraccion_anio

__all__ = [
    "FERIADOS_ADICIONALES", "ajustar", "calendario_pagos", "es_habil", "feriados_entre", "fraccion_anio",
    "fracciones", "indice_camara", "sumar_habiles", "sumar_meses", "uf_del_periodo",
]

# Feriados que la librería holidays no registra porque fueron regionales, pero
# que cerraron el mercado financiero de Santiago.
FERIADOS_ADICIONALES = {
    date(2018, 1, 16): "Visita del papa Francisco, feriado en la Región Metropolitana",
}

CONVENCIONES_AJUSTE = ("sin_ajuste", "siguiente", "siguiente_modificado", "anterior")


def _a_fecha(fecha) -> date:
    return pd.Timestamp(fecha).date()


@lru_cache(maxsize=1)
def _feriados() -> frozenset[date]:
    """Feriados nacionales más el feriado bancario del 31 de diciembre, entre 1990 y 2100."""
    nacionales = holidays.Chile(years=range(1990, 2101), categories=("public", "bank"))
    return frozenset(nacionales) | frozenset(FERIADOS_ADICIONALES)


def feriados_entre(inicio, fin) -> pd.Series:
    """Feriados entre dos fechas, con su nombre, incluidos los que caen en fin de semana."""
    inicio, fin = _a_fecha(inicio), _a_fecha(fin)
    nombres = dict(holidays.Chile(years=range(inicio.year, fin.year + 1), categories=("public", "bank")))
    nombres.update(FERIADOS_ADICIONALES)
    seleccion = {d: n for d, n in nombres.items() if inicio <= d <= fin}
    return pd.Series(seleccion, dtype=object, name="feriado").sort_index()


def es_habil(fecha) -> bool:
    """Verdadero si la fecha no es sábado, domingo ni feriado en Chile."""
    d = _a_fecha(fecha)
    return d.weekday() < 5 and d not in _feriados()


def ajustar(fecha, convencion: str = "siguiente_modificado") -> date:
    """Mueve una fecha a día hábil.

    ``siguiente`` avanza al próximo día hábil. ``siguiente_modificado`` hace lo
    mismo salvo que eso cambie el mes; en ese caso retrocede, para que un pago de
    fin de mes no caiga en el mes siguiente. ``anterior`` retrocede.
    """
    d = _a_fecha(fecha)
    if convencion == "sin_ajuste":
        return d
    if convencion in ("siguiente", "siguiente_modificado"):
        nueva = d
        while not es_habil(nueva):
            nueva += timedelta(days=1)
        if convencion == "siguiente" or nueva.month == d.month:
            return nueva
        convencion = "anterior"
    if convencion == "anterior":
        nueva = d
        while not es_habil(nueva):
            nueva -= timedelta(days=1)
        return nueva
    raise ValueError(f"Convención de ajuste desconocida: {convencion}. Opciones: {CONVENCIONES_AJUSTE}")


def sumar_habiles(fecha, n: int) -> date:
    """Avanza (o retrocede, si n es negativo) n días hábiles."""
    d = _a_fecha(fecha)
    paso = 1 if n >= 0 else -1
    for _ in range(abs(n)):
        d += timedelta(days=paso)
        while not es_habil(d):
            d += timedelta(days=paso)
    return d


def sumar_meses(fecha, meses: int) -> date:
    """Suma meses calendario sin ajustar. Si el día no existe, usa el último del mes: 31-01 + 1 mes = 28-02."""
    return (pd.Timestamp(fecha) + pd.DateOffset(months=meses)).date()


def calendario_pagos(inicio, vencimiento, meses: int, convencion: str = "siguiente_modificado") -> list[date]:
    """Fecha de inicio y fechas de pago, generadas hacia adelante desde el inicio.

    Cada fecha es inicio + k·meses, sin acumular ajustes. Si el plazo no es un
    múltiplo exacto del período, el último período queda más corto. Todas las
    fechas se ajustan a día hábil con la misma convención. Reproduce
    ``ql.Schedule`` con la regla ``DateGeneration.Forward``.
    """
    inicio, vencimiento = _a_fecha(inicio), _a_fecha(vencimiento)
    if vencimiento <= inicio:
        raise ValueError("El vencimiento debe ser posterior al inicio.")
    fechas, k = [inicio], 1
    while (siguiente := sumar_meses(inicio, k * meses)) < vencimiento:
        fechas.append(siguiente)
        k += 1
    fechas.append(vencimiento)
    ajustadas: list[date] = []
    for f in fechas:
        f = ajustar(f, convencion)
        if not ajustadas or f > ajustadas[-1]:
            ajustadas.append(f)
    return ajustadas


def fracciones(inicio, fechas, convencion: str = "act/365") -> np.ndarray:
    """Fracción de año desde ``inicio`` hasta cada fecha, vectorizada para act/360 y act/365."""
    inicio = pd.Timestamp(inicio)
    indice = pd.DatetimeIndex(pd.to_datetime(list(fechas)))
    if convencion in ("act/360", "act/365"):
        dias = (indice - inicio).days.to_numpy(dtype=float)
        return dias / (360.0 if convencion == "act/360" else 365.0)
    return np.array([fraccion_anio(inicio, f, convencion) for f in indice])


def uf_del_periodo(uf_dia_9: float, variacion_ipc: float, dia_9) -> pd.Series:
    """UF de cada día entre el 10 de un mes y el 9 del mes siguiente.

    El Banco Central reajusta la UF día a día para que en ese período acumule la
    variación del IPC del mes anterior: UF(9 + k) = UF(9) · (1 + IPC)^(k/d), con d
    los días del período, redondeada a dos decimales. ``variacion_ipc`` va en
    decimales: 0,004 para un IPC de 0,4%.
    """
    d9 = pd.Timestamp(dia_9)
    if d9.day != 9:
        raise ValueError("El período de la UF parte el día 9.")
    fin = d9 + pd.DateOffset(months=1)
    dias = (fin - d9).days
    k = np.arange(1, dias + 1)
    valores = np.round(uf_dia_9 * (1 + variacion_ipc) ** (k / dias), 2)
    return pd.Series(valores, index=pd.date_range(d9 + pd.Timedelta(days=1), fin, name="fecha"), name="uf")


def indice_camara(tasas: pd.Series, base: float = 10_000.0) -> pd.Series:
    """Índice cámara promedio (ICP) reconstruido desde la tasa interbancaria diaria.

    Cada día hábil el índice capitaliza la tasa del día, anual y lineal en base
    360, hasta el día hábil siguiente: ICP(t+1) = ICP(t) · (1 + tasa(t) · n / 360),
    con n los días corridos entre ambas fechas. ``tasas`` va en porcentaje, como
    la publica el Banco Central. La ABIF publica el índice oficial; esta
    reconstrucción sirve para valorizar la pata flotante de un swap cámara y para
    medir la tasa efectivamente pagada en un período.
    """
    tasas = tasas.dropna().sort_index()
    dias = np.diff(tasas.index.to_numpy()).astype("timedelta64[D]").astype(float)
    factores = 1 + tasas.to_numpy(dtype=float)[:-1] / 100 * dias / 360
    valores = base * np.concatenate([[1.0], np.cumprod(factores)])
    return pd.Series(valores, index=tasas.index, name="icp")
