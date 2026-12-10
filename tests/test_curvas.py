from datetime import date, timedelta

import numpy as np
import pytest
import QuantLib as ql
from dsaplicado.frm_avanzado import bootstrap_par
from scipy.integrate import quad

from cuantbanca import curvas

# Cotizaciones del 4 de diciembre de 2026 en la Base de Datos Estadísticos del Banco Central, en porcentaje.
FECHA = date(2026, 12, 4)
SWAP_PESOS = {"90d": 4.64, "180d": 4.67035264258175, "360d": 4.81264917828828, "2a": 5.11683249978285,
              "3a": 5.24872932047835, "4a": 5.34511689077914, "5a": 5.44150566920054, "10a": 5.81692609122362}
SWAP_UF = {"1a": 1.58183714200137, "2a": 1.66803672871529, "3a": 1.86579250339098, "4a": 2.01791590932339,
           "5a": 2.18018430062294, "10a": 2.64165431331724, "20a": 2.38302475332286}

CLASES_QUANTLIB = {"lineal_cero": ql.PiecewiseLinearZero, "loglineal_factores": ql.PiecewiseLogLinearDiscount,
                   "cubica_natural_cero": ql.PiecewiseNaturalCubicZero}


def a_ql(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def instrumentos(cotizaciones):
    return [curvas.swap_camara(FECHA, plazo, tasa / 100) for plazo, tasa in cotizaciones.items()]


def curva_quantlib(lista, metodo):
    """La misma curva en QuantLib: cada swap como un bono a la par con las mismas fechas."""
    hoy = a_ql(FECHA)
    ql.Settings.instance().evaluationDate = hoy
    ayudantes = []
    for ins in lista:
        fechas = ql.Schedule(ql.DateVector([a_ql(f) for f in ins.fechas]), ql.NullCalendar(), ql.Unadjusted)
        ayudantes.append(ql.FixedRateBondHelper(ql.QuoteHandle(ql.SimpleQuote(100.0)), 0, 100.0, fechas, [ins.tasa],
                                                ql.Actual360(), ql.Unadjusted, 100.0, hoy))
    return CLASES_QUANTLIB[metodo](hoy, ayudantes, ql.Actual365Fixed())


@pytest.mark.parametrize("metodo", curvas.METODOS)
@pytest.mark.parametrize("cotizaciones", [SWAP_PESOS, SWAP_UF], ids=["pesos", "uf"])
def test_bootstrap_reprecia_cada_instrumento(metodo, cotizaciones):
    lista = instrumentos(cotizaciones)
    curva = curvas.bootstrap(lista, metodo)
    for ins in lista:
        assert ins.valor(curva) == pytest.approx(1.0, abs=1e-13)
        unitario = curvas.swap_camara(FECHA, ins.nombre.split()[-1], 1.0)
        assert curvas.tasa_par(curva, unitario) == pytest.approx(ins.tasa, abs=1e-12)


@pytest.mark.parametrize("metodo", curvas.METODOS)
@pytest.mark.parametrize("cotizaciones", [SWAP_PESOS, SWAP_UF], ids=["pesos", "uf"])
def test_coincide_con_quantlib_en_todos_los_dias(metodo, cotizaciones):
    lista = instrumentos(cotizaciones)
    propia = curvas.bootstrap(lista, metodo)
    referencia = curva_quantlib(lista, metodo)
    dias = np.arange(1, (lista[-1].fechas[-1] - FECHA).days + 1)
    esperado = np.array([referencia.discount(a_ql(FECHA + timedelta(days=int(d)))) for d in dias])
    assert np.max(np.abs(propia.factor(dias / 365) - esperado)) < 1e-10


def test_con_flujos_en_los_nodos_coincide_con_bootstrap_par_de_dsaplicado():
    plazos = np.arange(1, 11) / 2
    tasas = np.array([4.3, 4.4, 4.6, 4.7, 4.75, 4.8, 4.9, 5.0, 5.05, 5.1]) / 100
    esperado = bootstrap_par(plazos, tasas, frecuencia=2)
    for metodo in curvas.METODOS:
        curva = curvas.bootstrap([curvas.bono_par_tesoro(p, r) for p, r in zip(plazos, tasas)], metodo)
        assert np.allclose(curva.factores, esperado, atol=1e-13)


@pytest.mark.parametrize("metodo", curvas.METODOS)
def test_forward_instantaneo_integra_al_factor_de_descuento(metodo):
    curva = curvas.bootstrap(instrumentos(SWAP_PESOS), metodo)
    for t in [0.1, 0.7, 2.3, 4.9, 8.0]:
        integral, _ = quad(curva.forward_instantaneo, 0, t, points=list(curva.tiempos[curva.tiempos < t]), limit=200)
        assert integral == pytest.approx(-np.log(curva.factor(t)), abs=1e-9)


@pytest.mark.parametrize("metodo", curvas.METODOS)
def test_desplazamiento_paralelo_exacto_en_todo_plazo(metodo):
    curva = curvas.bootstrap(instrumentos(SWAP_PESOS), metodo)
    plazos = np.linspace(0.01, 12, 300)
    assert np.allclose(curva.desplazar(1).cero(plazos) - curva.cero(plazos), 1e-4, atol=1e-13)


def test_convenciones_del_swap_camara():
    corto = curvas.swap_camara(FECHA, "90d", 0.05)
    assert corto.fechas == (FECHA, date(2027, 3, 4))
    assert corto.montos[0] == pytest.approx(1 + 0.05 * 90 / 360)
    assert len(curvas.swap_camara(FECHA, "18m", 0.05).montos) == 1
    largo = curvas.swap_camara(FECHA, "2a", 0.05)
    assert len(largo.montos) == 4
    assert largo.fechas[-1] == date(2028, 12, 4)


def test_svensson_reproduce_la_curva_de_la_reserva_federal():
    # Parámetros y tasas cero publicados por la Reserva Federal (Gürkaynak, Sack y Wright).
    casos = [
        ({"beta0": 5.22091631375372, "beta1": -5.01293364762447, "beta2": -4.63807275879222,
          "beta3": -4.93427962601552, "tau1": 1.52292642407947, "tau2": 9.99492289893037},
         {1: 0.319700002670288, 2: 0.663299977779388, 5: 1.67509996891022, 10: 2.45560002326965,
          20: 3.02060008049011, 30: 3.41409993171692}),
        ({"beta0": 2.24768985770033e-14, "beta1": 4.30533522088071, "beta2": 4.27507770165148,
          "beta3": 16.4133830258308, "tau1": 1.8780902942867, "tau2": 16.0074954771475},
         {1: 4.6345, 2: 4.7495, 5: 4.7869, 10: 5.0011, 20: 5.4712, 30: 5.4315}),
    ]
    for parametros, publicadas in casos:
        plazos = np.array(list(publicadas))
        assert np.allclose(curvas.curva_svensson(parametros, plazos), list(publicadas.values()), atol=6e-5)


def test_ajuste_svensson_recupera_una_curva_conocida():
    verdadero = {"beta0": 0.055, "beta1": -0.01, "beta2": 0.02, "beta3": -0.015, "tau1": 1.2, "tau2": 6.0}
    plazos = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30])
    ajuste = curvas.ajustar_svensson(plazos, curvas.curva_svensson(verdadero, plazos))
    assert ajuste["rmse"] < 1e-7
    nuevos = np.linspace(0.2, 30, 50)
    assert np.allclose(curvas.curva_svensson(ajuste, nuevos), curvas.curva_svensson(verdadero, nuevos), atol=1e-6)


def test_forward_svensson_integra_a_la_tasa_cero():
    parametros = {"beta0": 0.05, "beta1": -0.02, "beta2": 0.01, "beta3": 0.015, "tau1": 1.5, "tau2": 8.0}
    for t in [0.5, 3.0, 12.0]:
        integral, _ = quad(lambda s: curvas.forward_svensson(parametros, s), 0, t)
        assert integral / t == pytest.approx(curvas.curva_svensson(parametros, [t])[0], abs=1e-10)


def test_curva_svensson_descuenta_con_su_tasa_cero():
    parametros = {"beta0": 0.05, "beta1": -0.02, "beta2": 0.01, "beta3": 0.015, "tau1": 1.5, "tau2": 8.0}
    curva = curvas.CurvaSvensson(parametros)
    plazos = np.array([0.5, 2.0, 10.0])
    assert np.allclose(curva.factor(plazos), np.exp(-curvas.curva_svensson(parametros, plazos) * plazos))
    assert curva.factor(2.0) == pytest.approx(np.exp(-curva.cero(2.0) * 2.0))
    bono = curvas.bono_par_tesoro(2.0, 0.04)
    assert bono.valor(curva) == pytest.approx(float(np.dot(bono.montos, curva.factor(bono.tiempos))))


def test_curva_rechaza_nodos_invalidos():
    with pytest.raises(ValueError):
        curvas.Curva([1.0, 0.5], [0.95, 0.97])
    with pytest.raises(ValueError):
        curvas.Curva([0.5, 1.0], [0.97, 0.95], metodo="otro")
