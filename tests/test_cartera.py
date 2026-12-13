from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from cuantbanca import cartera as ca, curvas

FECHA = date(2026, 12, 4)
SWAP_PESOS = {"90d": 0.0464, "180d": 0.0467, "360d": 0.0481, "2a": 0.0512, "3a": 0.0525, "4a": 0.0535, "5a": 0.0544,
              "10a": 0.0582}
SWAP_UF = {"1a": 0.0158, "2a": 0.0167, "3a": 0.0187, "4a": 0.0202, "5a": 0.0218, "10a": 0.0264, "20a": 0.0238}
TESORO = {"3m": 0.043, "6m": 0.045, "1a": 0.046, "2a": 0.047}
ICP = pd.Series(10_000.0, index=pd.date_range("2026-01-01", "2026-12-31", freq="D"))


def mercado(swap_pesos=SWAP_PESOS, fecha=FECHA, icp=ICP, bonos=None, dolar=950.0, uf=41_000.0):
    return ca.construir_mercado(fecha, swap_pesos, SWAP_UF, TESORO, uf, dolar, icp, bonos)


def test_swap_pactado_a_la_par_vale_cero():
    m = mercado()
    swap = ca.swap_camara("swap", FECHA, "5a", SWAP_PESOS["5a"], 10_000)
    assert swap.valor(m) == pytest.approx(0.0, abs=1e-8)
    swap_uf = ca.swap_uf_camara("swap UF", FECHA, "5a", SWAP_UF["5a"], 1.0, m.uf)
    assert swap_uf.valor(m) == pytest.approx(0.0, abs=1e-6)


def test_forward_al_precio_justo_vale_cero():
    m = mercado()
    vencimiento = ca.forward_dolar("f", FECHA, 12, 1.0, 1.0).patas[0].fechas[0]
    t = (vencimiento - FECHA).days / 365
    justo = m.dolar * m.curvas["USD"].factor(t) / m.curvas["CLP"].factor(t)
    assert ca.forward_dolar("f", FECHA, 12, justo, 20).valor(m) == pytest.approx(0.0, abs=1e-8)


def test_pata_camara_vale_el_nocional_capitalizado_y_paga_cupones():
    icp = pd.Series(10_000 * 1.0001 ** np.arange(400), index=pd.date_range("2026-01-01", periods=400, freq="D"))
    pata = ca.PataCamara(1_000.0, (date(2026, 1, 1), date(2026, 7, 1), date(2027, 1, 4)))
    m = replace(mercado(icp=icp), fecha=date(2026, 3, 1))
    assert pata.valor(m) == pytest.approx(1_000 * icp["2026-03-01"] / icp["2026-01-01"])
    m_julio = replace(m, fecha=date(2026, 7, 2))
    assert pata.valor(m_julio) == pytest.approx(1_000 * icp["2026-07-02"] / icp["2026-07-01"])
    cupon = pata.pagado(date(2026, 6, 30), date(2026, 7, 1), m_julio)
    assert cupon == pytest.approx(1_000 * (icp["2026-07-01"] / icp["2026-01-01"] - 1))


def test_spread_calibrado_reproduce_el_precio_por_tir():
    posicion = ca.bono("BCP", FECHA, 5, 0.055, 1_000, "CLP", "BCP")
    tasas = pd.Series({2.0: 0.051, 5.0: 0.056, 10.0: 0.06})
    m = mercado(bonos={"BCP": (posicion.patas[0], tasas)})
    tir = ca.tasa_interpolada(tasas, (posicion.patas[0].fechas[-1] - FECHA).days / 365)
    assert posicion.valor(m) == pytest.approx(ca.precio_con_tir(posicion.patas[0], FECHA, tir), rel=1e-12)


def test_delta_de_un_flujo_en_un_nodo():
    m = mercado()
    curva = m.curvas["CLP"]
    t = curva.tiempos[4]
    fecha_flujo = FECHA + timedelta(days=round(t * 365))
    posicion = ca.Posicion("cero", (ca.PataFija((fecha_flujo,), (100.0,), "CLP"),))
    sens = ca.sensibilidades([posicion], m)
    esperado = -t * posicion.valor(m) * ca.PUNTO_BASE
    assert sens.loc["CLP 3a", "delta"] == pytest.approx(esperado, rel=1e-6)
    otros = sens.drop("CLP 3a")["delta"]
    assert np.allclose(otros, 0.0, atol=1e-10)


def test_hessiano_de_un_flujo_con_spread():
    m = replace(mercado(), spreads={"X": 0.01})
    curva = m.curvas["CLP"]
    t = curva.tiempos[4]
    posicion = ca.Posicion("cero", (ca.PataFija((FECHA + timedelta(days=round(t * 365)),), (100.0,), "CLP", "X"),))
    factores = [("curva", "CLP", 4), ("spread", "X")]
    h = ca.hessiano([posicion], m, factores)
    esperado = t ** 2 * posicion.valor(m) * ca.PUNTO_BASE ** 2
    assert np.allclose(h.to_numpy(), esperado, rtol=1e-4)
    assert h.index.tolist() == ["CLP 3a", "spread X"]


def test_la_explicacion_suma_el_resultado_total():
    posiciones = [ca.swap_camara("swap", FECHA, "5a", 0.05, 10_000),
                  ca.forward_dolar("fwd", FECHA, 12, 960.0, 20),
                  ca.swap_uf_camara("swap UF", FECHA, "5a", 0.02, 0.5, 41_000)]
    ayer = mercado()
    hoy_fecha = date(2026, 12, 7)
    hoy_sin_mover = mercado(fecha=hoy_fecha)
    movidas = {k: v + 0.0003 for k, v in SWAP_PESOS.items()}
    hoy = mercado(swap_pesos=movidas, fecha=hoy_fecha, dolar=955.0, uf=41_010.0)
    resultado = ca.explicar_dia(posiciones, ayer, hoy_sin_mover, hoy)
    partes = resultado["tiempo"] + resultado["reajuste UF"] + resultado["mercado"]
    assert partes == pytest.approx(resultado["total"], abs=1e-9)
    sens, cambios = resultado["sensibilidades"], resultado["cambios"]
    explicado = (sens["delta"] * cambios).sum() + 0.5 * (sens["gamma"] * cambios ** 2).sum()
    assert explicado == pytest.approx(resultado["mercado"], rel=1e-3)


def test_prueba_de_atribucion():
    rng = np.random.default_rng(0)
    hpl = rng.normal(size=250)
    assert ca.prueba_atribucion(hpl, hpl)["zona"] == "verde"
    assert ca.prueba_atribucion(hpl, hpl + rng.normal(scale=0.05, size=250))["zona"] == "verde"
    assert ca.prueba_atribucion(hpl, rng.normal(size=250))["zona"] == "roja"
