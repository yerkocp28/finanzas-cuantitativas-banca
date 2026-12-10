from datetime import date

import numpy as np
import pandas as pd
import pytest

from cuantbanca import curvas, inflacion as inf


def curva_plana(tasa_continua: float) -> curvas.Curva:
    plazos = np.array([0.5, 1, 2, 5, 10, 20])
    return curvas.Curva(plazos, np.exp(-tasa_continua * plazos))


def test_compensacion_con_curvas_planas():
    nominal, real = curva_plana(0.05), curva_plana(0.02)
    esperado = np.exp(0.03) - 1
    assert inf.compensacion(nominal, real, 1.0) == pytest.approx(esperado, abs=1e-12)
    assert inf.compensacion(nominal, real, 2.0, 5.0) == pytest.approx(esperado, abs=1e-12)
    assert inf.uf_forward(nominal, real, 10.0) == pytest.approx(np.exp(0.3), abs=1e-12)


def test_compensacion_forward_encadena_con_la_spot():
    nominal = curvas.Curva([1, 2, 5], np.exp(-np.array([0.05, 0.052, 0.055]) * [1, 2, 5]))
    real = curvas.Curva([1, 2, 5], np.exp(-np.array([0.015, 0.017, 0.021]) * [1, 2, 5]))
    spot1, spot2 = inf.compensacion(nominal, real, 1.0), inf.compensacion(nominal, real, 2.0)
    forward = inf.compensacion(nominal, real, 1.0, 2.0)
    assert (1 + spot1) * (1 + forward) == pytest.approx((1 + spot2) ** 2, abs=1e-12)


@pytest.mark.parametrize("fecha, esperado", [
    (date(2026, 12, 7), date(2026, 12, 9)), (date(2026, 12, 9), date(2027, 1, 9)),
    (date(2026, 12, 31), date(2027, 1, 9)), (date(2027, 1, 5), date(2027, 1, 9)), (date(2027, 1, 31), date(2027, 2, 9)),
])
def test_fecha_uf_conocida(fecha, esperado):
    assert inf.fecha_uf_conocida(fecha) == pd.Timestamp(esperado)


def test_variacion_uf_entre_fechas():
    uf = pd.Series(np.linspace(100, 110, 731), index=pd.date_range("2024-01-01", periods=731, freq="D"))
    resultado = inf.variacion_uf(uf, [pd.Timestamp("2024-01-01"), pd.Timestamp("2025-06-01")], dias=365)
    assert len(resultado) == 1
    assert resultado.iloc[0] == pytest.approx(uf.iloc[365] / uf.iloc[0] - 1)


def test_variacion_uf_mensual_usa_el_ultimo_dia_de_cada_mes():
    dias = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    uf = pd.Series(np.arange(len(dias), dtype=float) + 100, index=dias)
    mensual = inf.variacion_uf_mensual(uf)
    assert list(mensual.index) == [pd.Timestamp("2026-02-01"), pd.Timestamp("2026-03-01")]
    assert mensual.iloc[0] == pytest.approx(uf["2026-02-28"] / uf["2026-01-31"] - 1)


def test_flujos_desde_acumulado_reinicia_en_enero_y_respeta_meses_faltantes():
    meses = pd.to_datetime(["2025-11-01", "2025-12-01", "2026-01-01", "2026-02-01", "2026-04-01"])
    acumulado = pd.Series([110.0, 120.0, 15.0, 32.0, 70.0], index=meses)
    flujos = inf.flujos_desde_acumulado(acumulado)
    assert np.isnan(flujos.iloc[0])
    assert flujos.iloc[1] == 10.0
    assert flujos.iloc[2] == 15.0
    assert flujos.iloc[3] == 17.0
    assert np.isnan(flujos.iloc[4])  # falta marzo: no se puede saber el flujo de abril
    tabla = inf.flujos_desde_acumulado(pd.DataFrame({"a": acumulado, "b": 2 * acumulado}))
    assert tabla["b"].iloc[3] == 34.0


def test_posicion_neta_uf_recupera_un_parametro_conocido():
    rng = np.random.default_rng(1)
    meses = pd.date_range("2015-01-01", periods=140, freq="MS")
    activos = pd.Series(1_000_000 * 1.005 ** np.arange(140), index=meses)
    variacion = pd.Series(rng.normal(0.003, 0.003, 140), index=meses)
    tpm = pd.Series(rng.uniform(0.5, 11, 140), index=meses)
    dias = meses.days_in_month.to_numpy() / 365
    margen = activos.shift(1) * (0.03 * dias + 0.06 * variacion + 0.001 * tpm / 100 * dias + rng.normal(0, 2e-5, 140))
    resultado = inf.posicion_neta_uf(margen, activos, variacion, tpm)
    assert resultado["posicion_activos"] == pytest.approx(0.06, abs=0.01)
    assert resultado["meses"] == 139
    assert 0 < resultado["r2"] <= 1
