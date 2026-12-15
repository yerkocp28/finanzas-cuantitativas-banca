from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cuantbanca import capital as cap, cartera as ca, curvas

FECHA = date(2026, 12, 4)
SWAP_PESOS = {"90d": 0.0464, "180d": 0.0467, "360d": 0.0481, "2a": 0.0512, "3a": 0.0525, "4a": 0.0535, "5a": 0.0544,
              "10a": 0.0582}
SWAP_UF = {"1a": 0.0158, "2a": 0.0167, "3a": 0.0187, "4a": 0.0202, "5a": 0.0218, "10a": 0.0264, "20a": 0.0238}
TESORO = {"3m": 0.043, "6m": 0.045, "1a": 0.046, "2a": 0.047}
ICP = pd.Series(10_000.0, index=pd.date_range("2026-01-01", "2026-12-31", freq="D"))


def mercado(volatilidad=0.12):
    m = ca.construir_mercado(FECHA, SWAP_PESOS, SWAP_UF, TESORO, 41_000.0, 950.0, ICP)
    return replace(m, volatilidad=volatilidad)


# --- Norma chilena: ejemplos del Anexo 3 del informe normativo de la CMF (2026) -------


def test_duracion_del_bono_del_anexo_de_la_cmf():
    d = cap.duracion_modificada([1, 2, 3, 4, 5], [60, 60, 60, 60, 1_060], precio=959)
    assert d["tasa"] == pytest.approx(0.07, abs=1e-4)
    assert d["macaulay"] == pytest.approx(4.452, abs=1e-3)
    assert d["modificada"] == pytest.approx(4.161, abs=1e-3)


def test_metodo_de_duracion_reproduce_el_ejemplo_de_bonos_de_la_cmf():
    # Bono A largo y bono B corto en la banda de 3 a 4 años: APRM de 68,38.
    posiciones = pd.DataFrame({"moneda": ["CLP", "CLP"], "valor": [959, -800], "duracion": [4.2, 4.4], "plazo": [5, 5],
                               "banda": [6, 6]})
    r = cap.riesgo_general_tasa_cmf(posiciones, "duracion")
    assert r["posición neta"] == pytest.approx(32.2224 - 28.16)
    assert r["ajuste vertical"] == pytest.approx(0.05 * 28.16)
    assert r["cargo"] * cap.FACTOR_APR == pytest.approx(68.38, abs=0.005)


def test_metodo_de_duracion_reproduce_el_ejemplo_del_swap_de_la_cmf():
    # Swap que paga 5% fijo contra flotante, curva plana de 6%: APRM de 2.079,63 con los redondeos de la CMF.
    fija = cap.duracion_modificada([1, 2, 3], [500, 500, 10_500], tasa=0.06)
    flotante = cap.duracion_modificada([1], [10_600], tasa=0.06)
    assert fija["modificada"] == pytest.approx(2.695, abs=1e-3)
    assert flotante["modificada"] == pytest.approx(0.943, abs=1e-3)
    redondeado = pd.DataFrame({"moneda": ["CLP", "CLP"], "valor": [-9_732.50, 10_000], "duracion": [2.695, 0.943],
                               "plazo": [3, 1]})
    r = cap.riesgo_general_tasa_cmf(redondeado, "duracion")
    assert r["detalle horizontal"]["zonas 1 y 2"] == pytest.approx(0.40 * 94.30)
    # La CMF redondea la sensibilidad de la pata fija a 222,95 antes de sumar; de ahí la diferencia de centésimas.
    assert r["cargo"] * cap.FACTOR_APR == pytest.approx(2_079.63, abs=0.05)
    exacto = pd.DataFrame({"moneda": ["CLP", "CLP"], "valor": [-fija["precio"], flotante["precio"]],
                           "duracion": [fija["modificada"], flotante["modificada"]], "plazo": [3, 1]})
    assert cap.riesgo_general_tasa_cmf(exacto, "duracion")["cargo"] * cap.FACTOR_APR == pytest.approx(2_079.63, abs=0.5)


def test_bandas_con_limite_superior_inclusivo():
    assert list(cap.banda_cmf([0.05, 1 / 12, 0.1, 1.0, 1.01, 5.0, 5.01, 20.0, 25.0])) == [0, 0, 1, 3, 4, 7, 8, 11, 12]
    assert list(cap.ZONAS_CMF[cap.banda_cmf([0.5, 4.5, 6.0])]) == [1, 2, 3]


def test_metodo_de_vencimiento_con_compensaciones_dentro_y_entre_zonas():
    # Pesos: 1.000 activo a 5,5 años (zona 3), 600 pasivo a 12 años (zona 3), 2.000 pasivo a 2 meses (zona 1).
    posiciones = pd.DataFrame({"moneda": ["CLP"] * 3, "valor": [1_000.0, -600.0, -2_000.0], "plazo": [5.5, 12, 2 / 12]})
    r = cap.riesgo_general_tasa_cmf(posiciones, "vencimiento")
    largo, corto_largo, corto_corto = 1_000 * 0.0329, 600 * 0.0459, 2_000 * 0.0021
    assert r["ajuste vertical"] == 0.0
    assert r["detalle horizontal"]["zona 3"] == pytest.approx(0.30 * corto_largo)
    residuo_zona_3 = largo - corto_largo
    assert r["detalle horizontal"]["zonas 1 y 3"] == pytest.approx(1.00 * min(residuo_zona_3, corto_corto))
    assert r["posición neta"] == pytest.approx(abs(largo - corto_largo - corto_corto))


def test_ajuste_vertical_dentro_de_una_banda():
    posiciones = pd.DataFrame({"moneda": ["UR", "UR"], "valor": [100.0, -90.0], "plazo": [8.0, 9.0]})
    r = cap.riesgo_general_tasa_cmf(posiciones, "vencimiento")
    assert r["ajuste vertical"] == pytest.approx(0.10 * 90 * 0.0304)
    assert r["posición neta"] == pytest.approx(10 * 0.0304)


def test_riesgo_de_moneda_extranjera_toma_el_mayor_lado():
    assert cap.riesgo_moneda_cmf({"USD": -1_000.0, "EUR": 300.0, "BRL": 100.0}) == pytest.approx(0.08 * 1_000)
    assert cap.riesgo_moneda_cmf({"USD": 1_000.0, "BRL": 500.0}) == pytest.approx(0.08 * 1_000 + 0.12 * 500)


def test_riesgo_especifico_cero_para_el_estado_de_chile_en_moneda_local():
    assert cap.prm_especifico_cmf("soberano", "A", 5.0, local_estado_chile=True) == 0.0
    assert cap.prm_especifico_cmf("soberano", "A", 5.0) == pytest.approx(0.016)
    assert cap.prm_especifico_cmf("soberano", "AA", 5.0) == 0.0
    assert cap.prm_especifico_cmf("grado de inversión", "BBB", 0.3) == pytest.approx(0.0035)
    assert cap.prm_especifico_cmf("otros", "BB", 3.0) == pytest.approx(0.08)
    assert cap.prm_especifico_cmf("otros", "B", 3.0) == pytest.approx(0.12)


def test_cargo_gamma_del_metodo_delta_plus_coincide_con_la_gamma_analitica():
    m = mercado()
    opcion = ca.opcion_dolar("call", FECHA, 6, 950.0, 10.0)
    pata = opcion.patas[0]
    t = (pata.vencimiento - FECHA).days / 365
    df_clp, df_usd = m.curvas["CLP"].factor(t), m.curvas["USD"].factor(t)
    forward = m.dolar * df_usd / df_clp
    d1 = (np.log(forward / 950) + m.volatilidad ** 2 * t / 2) / (m.volatilidad * np.sqrt(t))
    gamma = -10 * df_usd * stats.norm.pdf(d1) / (m.dolar * m.volatilidad * np.sqrt(t))
    cargos = cap.cargos_delta_plus_cmf([opcion], m)
    assert cargos["gamma"] == pytest.approx(0.5 * abs(gamma) * (0.08 * m.dolar) ** 2, rel=1e-4)
    vega = 10 * m.dolar * df_usd * stats.norm.pdf(d1) * np.sqrt(t)
    assert cargos["vega"] == pytest.approx(vega * 0.25 * m.volatilidad, rel=1e-4)


# --- Opción de dólar ----------------------------------------------------------------------


def test_paridad_put_call_de_la_opcion_de_dolar():
    m = mercado()
    call = ca.opcion_dolar("c", FECHA, 9, 980.0, 1.0, "call", compra=True)
    put = ca.opcion_dolar("p", FECHA, 9, 980.0, 1.0, "put", compra=True)
    forward = ca.forward_dolar("f", FECHA, 9, 980.0, 1.0, vende=False)
    assert call.valor(m) - put.valor(m) == pytest.approx(forward.valor(m), abs=1e-9)


# --- FRTB: tablas, correlaciones y agregación --------------------------------------------


def test_correlaciones_girr_de_la_tabla_2_de_basilea():
    rho = cap.correlacion_girr(cap.PLAZOS_GIRR)
    plazos = list(cap.PLAZOS_GIRR)
    assert rho[plazos.index(0.25), plazos.index(0.5)] == pytest.approx(0.970, abs=5e-4)
    assert rho[plazos.index(1), plazos.index(5)] == pytest.approx(0.887, abs=5e-4)
    assert rho[plazos.index(10), plazos.index(30)] == pytest.approx(0.942, abs=5e-4)
    assert rho[plazos.index(0.25), plazos.index(30)] == pytest.approx(0.40)
    assert cap.correlacion_girr([5.0, np.nan])[0, 1] == pytest.approx(0.40)


def test_escenarios_de_correlacion():
    assert cap.escenario_correlacion(0.5, "alto") == pytest.approx(0.625)
    assert cap.escenario_correlacion(0.9, "alto") == pytest.approx(1.0)
    assert cap.escenario_correlacion(0.5, "bajo") == pytest.approx(0.375)
    assert cap.escenario_correlacion(0.9, "bajo") == pytest.approx(0.8)


def test_agregacion_dentro_y_entre_cubetas():
    k, s = cap.capital_cubeta([10.0, -5.0], [[1, 0.5], [0.5, 1]])
    assert k == pytest.approx(np.sqrt(100 + 25 - 50))
    assert s == pytest.approx(5.0)
    assert cap.agregar_cubetas([3.0, 4.0], [3.0, 4.0], 0.5) == pytest.approx(np.sqrt(9 + 16 + 2 * 0.5 * 12))
    # Suma negativa: se usa la especificación alternativa con S_b acotado en ±K_b.
    alternativa = cap.agregar_cubetas([1.0, 1.0], [5.0, -5.0], 0.9)
    assert alternativa == pytest.approx(np.sqrt(2 - 2 * 0.9))


def test_carpas_suman_la_sensibilidad_paralela():
    m = mercado()
    bono = ca.bono("BCP", FECHA, 7, 0.055, 1_000, "CLP", None)
    girr = cap.sensibilidades_girr([bono], m)
    por_plazos = girr.loc[(girr["cubeta"] == "CLP") & girr["plazo"].notna(), "sensibilidad"].sum()
    uno = lambda t: cap.PUNTO_BASE * np.ones_like(np.asarray(t, dtype=float))
    paralela = (bono.valor(cap.chocar(m, curvas={"CLP": uno})) - bono.valor(m)) / cap.PUNTO_BASE
    assert por_plazos == pytest.approx(paralela, rel=2e-4)


def test_un_flujo_real_tiene_inflacion_igual_y_opuesta_a_la_tasa_nominal():
    m = mercado()
    pata = ca.PataFija((date(2031, 12, 4),), (1.0,), "UF")
    girr = cap.sensibilidades_girr([ca.Posicion("UF", (pata,))], m)
    nominal = girr.loc[(girr["cubeta"] == "CLP") & girr["plazo"].notna(), "sensibilidad"].sum()
    inflacion = girr.loc[girr["factor"] == "inflación", "sensibilidad"].iloc[0]
    assert inflacion == pytest.approx(-nominal, rel=1e-3)


def test_capital_delta_girr_de_un_solo_plazo():
    sens = pd.DataFrame({"cubeta": ["CLP"], "factor": ["5"], "plazo": [5.0], "sensibilidad": [-1_000.0]})
    assert cap.capital_delta_girr(sens)["capital"] == pytest.approx(1_000 * 0.011 / np.sqrt(2))
    assert cap.capital_delta_girr(sens, raiz_dos=False)["capital"] == pytest.approx(1_000 * 0.011)


def test_curvatura_de_un_forward_es_casi_cero_y_la_de_una_opcion_vendida_es_positiva():
    m = mercado()
    forward = ca.forward_dolar("f", FECHA, 6, 960.0, 10.0)
    s = cap.sensibilidad_fx([forward], m)
    arriba, abajo = cap.riesgo_curvatura([forward], m, cap.chocar(m, dolar=0.15), cap.chocar(m, dolar=-0.15), s, 0.15)
    assert abs(arriba) < 1e-6 and abs(abajo) < 1e-6
    opcion = ca.opcion_dolar("call", FECHA, 6, 960.0, 10.0)
    s = cap.sensibilidad_fx([opcion], m)
    arriba, abajo = cap.riesgo_curvatura([opcion], m, cap.chocar(m, dolar=0.15), cap.chocar(m, dolar=-0.15), s, 0.15)
    assert arriba > 0 and abajo > 0


# --- Incumplimiento y riesgo residual -----------------------------------------------------


def test_jtd_y_razon_de_beneficio_de_cobertura():
    assert cap.jtd(100.0, 102.0, 0.75) == pytest.approx(77.0)
    assert cap.jtd(-50.0, -49.0, 0.75) == pytest.approx(-36.5)
    assert cap.jtd(100.0, 100.0, 0.75, plazo=0.1) == pytest.approx(0.25 * 75.0)
    exposiciones = pd.DataFrame({"emisor": ["A", "B"], "cubeta": ["empresas", "empresas"], "calificacion": ["BBB", "A"],
                                 "jtd": [100.0, -50.0]})
    hbr = 100 / 150
    assert cap.capital_drc(exposiciones)["capital"] == pytest.approx(0.06 * 100 - hbr * 0.03 * 50)
    soberano = pd.DataFrame({"emisor": ["Chile"], "cubeta": ["soberanos"], "calificacion": ["A"], "jtd": [100.0]})
    assert cap.capital_drc(soberano, ponderador_soberano=0.0)["capital"] == 0.0
    assert cap.capital_rrao({"subyacente exótico": 1_000, "otro riesgo residual": 2_000}) == pytest.approx(12.0)


# --- Expected Shortfall y escenarios ------------------------------------------------------


def test_es_ajustado_por_horizontes_de_liquidez():
    es = {10: 100.0, 20: 60.0, 40: 30.0, 60: 0.0, 120: 0.0}
    esperado = np.sqrt(100 ** 2 + (60 * np.sqrt(1)) ** 2 + (30 * np.sqrt(2)) ** 2)
    assert cap.es_horizontes_liquidez(es) == pytest.approx(esperado)
    assert cap.imcc(100.0, {"GIRR": 60.0, "FX": 70.0}) == pytest.approx(115.0)


def test_capital_de_modelo_interno_toma_el_mayor_entre_el_ultimo_dato_y_el_promedio_multiplicado():
    serie = pd.Series([10.0] * 60 + [30.0], index=pd.bdate_range("2026-01-01", periods=61))
    capital = cap.capital_modelo_interno(serie)
    assert capital.iloc[60] == pytest.approx(15.0)
    assert np.isnan(capital.iloc[59])


def test_multiplicador_y_elegibilidad_por_backtesting():
    assert [cap.multiplicador_backtesting(n) for n in (0, 4, 5, 7, 9, 10, 25)] == [1.5, 1.5, 1.7, 1.83, 1.92, 2.0, 2.0]
    assert cap.mesa_elegible(12, 30) and not cap.mesa_elegible(13, 10) and not cap.mesa_elegible(3, 31)


def test_expected_shortfall_historico():
    resultados = np.arange(-20, 20, dtype=float)
    assert cap.expected_shortfall(resultados, 0.95) == pytest.approx(19.5)


def test_derivada_log_factor_coincide_con_diferencias_finitas():
    curva = mercado().curvas["CLP"]
    tiempos = np.array([0.1, 0.7, 2.5, 4.9, 12.0])
    derivada = cap.derivada_log_factor(curva, tiempos)
    h = 1e-6
    for k in range(len(curva.tiempos)):
        movida = curvas.Curva(curva.tiempos, curva.factores * np.exp(-h * np.eye(len(curva.tiempos))[k] * curva.tiempos),
                              curva.metodo)
        numerica = (np.log(movida.factor(tiempos)) - np.log(curva.factor(tiempos))) / h
        assert numerica == pytest.approx(derivada[:, k], abs=1e-6)


def test_valorizador_de_escenarios_coincide_con_la_revaluacion_completa():
    m = mercado()
    bcp = ca.bono("BCP", FECHA, 5, 0.055, 1_000, "CLP", "BCP")
    m = replace(m, spreads={"BCP": 0.001})
    cartera = [bcp, ca.bono("BTU", FECHA, 10, 0.02, 0.05, "UF", None),
               ca.swap_camara("swap", FECHA, "5a", 0.054, 500), ca.forward_dolar("f", FECHA, 12, 960, 2.0),
               ca.opcion_dolar("call", FECHA, 6, 955.0, 1.0)]
    valorizador = cap.ValorizadorEscenarios(cartera, m)
    rng = np.random.default_rng(0)
    n = 5
    choques = {moneda: rng.normal(0, 0.003, (n, len(m.curvas[moneda].tiempos))) for moneda in ("CLP", "UF", "USD")}
    choques.update({"BCP": rng.normal(0, 0.002, n), "dolar": rng.normal(0, 0.05, n), "volatilidad": rng.normal(0, 0.02, n)})
    rapidos = valorizador.valores(choques)
    for i in range(n):
        nuevas = {moneda: curvas.Curva(c.tiempos, c.factores * np.exp(-choques[moneda][i] * c.tiempos), c.metodo)
                  for moneda, c in m.curvas.items()}
        completo = replace(m, curvas=nuevas, spreads={"BCP": 0.001 + choques["BCP"][i]},
                           dolar=m.dolar * np.exp(choques["dolar"][i]), volatilidad=m.volatilidad + choques["volatilidad"][i])
        assert rapidos[i] == pytest.approx(sum(p.valor(completo) for p in cartera), rel=1e-12)
