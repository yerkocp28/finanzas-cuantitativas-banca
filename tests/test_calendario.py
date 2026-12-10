from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
import QuantLib as ql
from dsaplicado.frm_avanzado import fraccion_anio

from cuantbanca import calendario as cal

# Diferencias conocidas con el calendario de la Bolsa de Santiago de QuantLib:
# QuantLib no incluye los dos feriados nacionales del Bicentenario.
SOLO_EN_CUANTBANCA = {date(2010, 9, 17), date(2010, 9, 20)}


def a_ql(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def test_feriados_fijos_y_bancario():
    for d in [date(2026, 1, 1), date(2026, 5, 1), date(2026, 9, 18), date(2026, 12, 25), date(2026, 12, 31)]:
        assert not cal.es_habil(d)
    assert cal.es_habil(date(2026, 12, 9))
    assert not cal.es_habil(date(2026, 12, 12))  # sábado


def test_viernes_santo_y_feriado_regional_de_2018():
    assert not cal.es_habil(date(2026, 4, 3))
    assert not cal.es_habil(date(2018, 1, 16))


def test_dias_habiles_coinciden_con_quantlib():
    bolsa = ql.Chile(ql.Chile.SSE)
    distintos = set()
    d = date(2008, 1, 1)
    while d <= date(2040, 12, 31):
        if cal.es_habil(d) != bolsa.isBusinessDay(a_ql(d)):
            distintos.add(d)
        d += timedelta(days=1)
    assert distintos == SOLO_EN_CUANTBANCA


def test_siguiente_modificado_no_cambia_de_mes():
    # 31-01-2026 es sábado: el siguiente día hábil es 2 de febrero, así que retrocede al viernes 30.
    assert cal.ajustar(date(2026, 1, 31), "siguiente") == date(2026, 2, 2)
    assert cal.ajustar(date(2026, 1, 31), "siguiente_modificado") == date(2026, 1, 30)
    # 31-12-2026 es feriado bancario y 1-1-2027 feriado: retrocede al 30 de diciembre.
    assert cal.ajustar(date(2026, 12, 31), "siguiente_modificado") == date(2026, 12, 30)
    assert cal.ajustar(date(2026, 12, 9)) == date(2026, 12, 9)


def test_sumar_habiles_salta_fin_de_semana_y_feriados():
    assert cal.sumar_habiles(date(2026, 12, 30), 1) == date(2027, 1, 4)
    assert cal.sumar_habiles(date(2027, 1, 4), -1) == date(2026, 12, 30)


@pytest.mark.parametrize("inicio", [date(2026, 12, 4), date(2025, 8, 29), date(2024, 1, 31), date(2023, 6, 30)])
@pytest.mark.parametrize("anios", [2, 5, 10])
def test_calendario_de_pagos_coincide_con_quantlib(inicio, anios):
    vencimiento = cal.sumar_meses(inicio, 12 * anios)
    propio = cal.calendario_pagos(inicio, vencimiento, 6)
    calendario_ql = ql.Schedule(a_ql(inicio), a_ql(vencimiento), ql.Period(6, ql.Months), ql.Chile(ql.Chile.SSE),
                                ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    esperado = [date(d.year(), d.month(), d.dayOfMonth()) for d in calendario_ql]
    assert propio == esperado


def test_fracciones_vectorizadas_coinciden_con_dsaplicado():
    inicio = date(2026, 12, 4)
    fechas = [date(2027, 3, 4), date(2027, 12, 6), date(2031, 6, 4)]
    for convencion in ("act/360", "act/365", "30/360"):
        esperado = [fraccion_anio(inicio, f, convencion) for f in fechas]
        assert np.allclose(cal.fracciones(inicio, fechas, convencion), esperado)


def test_uf_reproduce_al_banco_central():
    # UF del 9 de octubre de 2026 e IPC de septiembre de 2026 (0,4%), publicados por el Banco Central.
    uf = cal.uf_del_periodo(41130.94, 0.004, date(2026, 10, 9))
    publicados = {date(2026, 10, 10): 41136.24, date(2026, 10, 11): 41141.53, date(2026, 10, 31): 41247.63,
                  date(2026, 11, 1): 41252.94, date(2026, 11, 9): 41295.46}
    for dia, valor in publicados.items():
        assert uf.loc[pd.Timestamp(dia)] == pytest.approx(valor, abs=1e-9)
    assert len(uf) == 31


def test_indice_camara_capitaliza_los_dias_corridos():
    tasas = pd.Series([4.5, 4.5, 4.75], index=pd.to_datetime(["2026-12-04", "2026-12-07", "2026-12-09"]))
    icp = cal.indice_camara(tasas, base=10_000)
    assert icp.iloc[1] == pytest.approx(10_000 * (1 + 0.045 * 3 / 360))
    assert icp.iloc[2] == pytest.approx(icp.iloc[1] * (1 + 0.045 * 2 / 360))
