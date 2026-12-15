"""Capital por riesgo de mercado: norma chilena, FRTB estándar y Expected Shortfall.

Tres maneras de medir cuánto capital consume una cartera de negociación:

- **Modelo estándar simplificado de la CMF** (Capítulo 21-7 de la RAN, con la
  Circular 2.378 de 2026). Las posiciones se reparten en trece bandas temporales
  por moneda: nacional no reajustable (CLP), reajustable (UR) y extranjera (MX).
  El cargo por riesgo general de tasa suma la posición neta ponderada, el ajuste
  vertical y los ajustes horizontales, por el método de vencimiento o por el de
  duración. Se agregan el riesgo específico, el de moneda extranjera y, para
  opciones, los cargos gamma y vega del método delta-plus.
- **Método estándar de FRTB** (Basilea, capítulos MAR21 a MAR23). Sensibilidades a
  factores de riesgo prescritos, ponderadas y agregadas con correlaciones
  regulatorias en tres escenarios, más el cargo por incumplimiento (DRC) y el
  recargo por riesgo residual.
- **Expected Shortfall de modelos internos** (MAR33). ES al 97,5% a diez días,
  ajustado por horizontes de liquidez y calibrado a un período de estrés.

Los montos están en millones de pesos. El capital se convierte en activos
ponderados por riesgo de mercado (APRM) multiplicándolo por 12,5.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from cuantbanca.cartera import Mercado, PataCamara, PataFija, PataOpcionDolar

FACTOR_APR = 12.5
PUNTO_BASE = 1e-4


def _valor(cartera, mercado: Mercado) -> float:
    return sum(p.valor(mercado) for p in cartera)


# =========================================================================================
# Modelo estándar simplificado de la CMF (Capítulo 21-7 de la RAN)
# =========================================================================================

BANDAS_CMF = ("< 1 mes", "1 – 3 meses", "3 – 6 meses", "6 – 12 meses", "1 – 2 años", "2 – 3 años", "3 – 4 años",
              "4 – 5 años", "5 – 7 años", "7 – 10 años", "10 – 15 años", "15 – 20 años", "> 20 años")
LIMITES_BANDAS_CMF = np.array([1 / 12, 3 / 12, 6 / 12, 1, 2, 3, 4, 5, 7, 10, 15, 20])
# La tabla de la CMF ubica la banda de 4 a 5 años en la zona 2; en Basilea (MAR40.28) está en la zona 3.
ZONAS_CMF = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3])
CAMBIO_TASA_CMF = {
    "CLP": np.array([115, 110, 105, 100, 90, 85, 80, 75, 70, 65, 60, 60, 60]) * PUNTO_BASE,
    "UR": np.array([500, 400, 300, 250, 180, 135, 100, 80, 60, 45, 35, 30, 30]) * PUNTO_BASE,
    "MX": np.array([210, 190, 175, 160, 145, 130, 120, 110, 100, 90, 80, 75, 70]) * PUNTO_BASE,
}
PRM_CMF = {
    "CLP": np.array([0.00, 0.21, 0.51, 0.86, 1.25, 1.69, 2.18, 2.71, 3.29, 3.92, 4.59, 5.31, 6.07]) / 100,
    "UR": np.array([0.38, 0.80, 1.14, 1.42, 1.67, 1.89, 2.12, 2.38, 2.67, 3.04, 3.49, 4.06, 4.75]) / 100,
    "MX": np.array([0.00, 0.21, 1.17, 2.09, 2.95, 3.77, 4.54, 5.26, 5.92, 6.54, 7.11, 7.63, 8.10]) / 100,
}
AJUSTE_VERTICAL_CMF = {"vencimiento": 0.10, "duracion": 0.05}
AJUSTE_HORIZONTAL_CMF = {"zona 1": 0.40, "zona 2": 0.30, "zona 3": 0.30, "zonas 1 y 2": 0.40, "zonas 2 y 3": 0.40,
                         "zonas 1 y 3": 1.00}
CANASTA_1_CMF = {"USD", "EUR", "AED", "AUD", "CAD", "CHF", "CNY", "CNH", "CZK", "DKK", "GBP", "HKD", "ILS", "JPY", "KRW",
                 "NOK", "NZD", "SAR", "SGD", "SKK", "SEK", "TWD", "XAU"}
MONEDA_CMF = {"CLP": "CLP", "UF": "UR", "USD": "MX"}


def banda_cmf(plazo) -> np.ndarray:
    """Índice de la banda temporal de la CMF para un plazo en años. El límite superior de cada banda es inclusivo."""
    return np.searchsorted(LIMITES_BANDAS_CMF, np.asarray(plazo, dtype=float), side="left")


def prm_especifico_cmf(categoria: str, calificacion: str, plazo: float, local_estado_chile: bool = False) -> float:
    """Ponderador de riesgo específico de tasa (numeral 3.1.1).

    ``categoria`` es 'soberano' (soberanos y bancos centrales), 'grado de inversión'
    (otras instituciones con grado de inversión) u 'otros'. ``calificacion`` es una
    nota de escala internacional como 'A+' o 'BB'. Las exposiciones en moneda local
    con el Estado de Chile o el Banco Central de Chile tienen ponderador cero.
    """
    if local_estado_chile:
        return 0.0
    if calificacion.lower().startswith("sin"):
        return 0.08
    notas = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-"]
    if calificacion not in notas:
        return 0.12
    posicion = notas.index(calificacion)
    if posicion >= 10:
        return 0.08
    if categoria == "soberano" and posicion <= 3:
        return 0.0
    if plazo <= 0.5:
        return 0.0040 if categoria == "soberano" else 0.0035
    return 0.0100 if plazo <= 2 else 0.0160


def tasa_interna(tiempos, montos, precio: float) -> float:
    """Tasa de capitalización anual que descuenta los flujos al precio."""
    tiempos, montos = np.asarray(tiempos, dtype=float), np.asarray(montos, dtype=float)
    return brentq(lambda y: float(np.sum(montos / (1 + y) ** tiempos)) - precio, -0.9, 5.0, xtol=1e-14)


def duracion_modificada(tiempos, montos, precio: float | None = None, tasa: float | None = None) -> dict:
    """Duración de Macaulay y modificada, en años, con tasa anual compuesta como en el Anexo 3 de la CMF.

    Se entrega el precio o la tasa; con el precio, la tasa es la tasa interna.
    """
    tiempos, montos = np.asarray(tiempos, dtype=float), np.asarray(montos, dtype=float)
    if tasa is None:
        tasa = tasa_interna(tiempos, montos, precio)
    valores = montos / (1 + tasa) ** tiempos
    macaulay = float(np.dot(tiempos, valores) / valores.sum())
    return {"tasa": tasa, "macaulay": macaulay, "modificada": macaulay / (1 + tasa), "precio": float(valores.sum())}


def posiciones_cmf(cartera, mercado: Mercado) -> pd.DataFrame:
    """Descompone la cartera en las posiciones que pide el Capítulo 21-7 para el riesgo general de tasa.

    - Una pata fija es una posición a su vencimiento residual, activa si se recibe
      y pasiva si se paga, en su moneda (CLP, UR o MX).
    - Una pata cámara es una posición a tasa flotante, asignada a su próximo pago,
      como en el ejemplo del Anexo 3 de la CMF.
    - Las opciones de dólar no entran a la escalera de tasas: su delta va al riesgo
      de moneda extranjera.

    La duración modificada se calcula con la tasa interna de cada pata, que es lo
    que usa el método de duración.
    """
    filas = []
    for posicion in cartera:
        for numero, pata in enumerate(posicion.patas):
            if isinstance(pata, PataFija):
                tiempos, montos = pata.flujos_pendientes(mercado.fecha)
                if len(tiempos) == 0:
                    continue
                valor = pata.valor(mercado)
                en_moneda = pata.valor_en_moneda(mercado)
                d = duracion_modificada(tiempos, montos, precio=en_moneda)
                filas.append({"posicion": posicion.nombre, "pata": numero, "moneda": MONEDA_CMF[pata.moneda], "tasa": "fija",
                              "valor": valor, "plazo": float(tiempos[-1]), "duracion": d["modificada"]})
            elif isinstance(pata, PataCamara):
                valor = pata.valor(mercado)
                proximo = min(d for d in pata.fechas if d > mercado.fecha)
                plazo = (proximo - mercado.fecha).days / 365
                pago = valor / mercado.curvas["CLP"].factor(plazo)
                d = duracion_modificada([plazo], [pago], precio=valor)
                filas.append({"posicion": posicion.nombre, "pata": numero, "moneda": "CLP", "tasa": "flotante",
                              "valor": valor, "plazo": plazo, "duracion": d["modificada"]})
    return pd.DataFrame(filas)


def _ajuste_horizontal(netas: np.ndarray) -> dict:
    """Compensación entre bandas dentro de cada zona y luego entre zonas (zonas 1-2, 2-3 y 1-3)."""
    cargo = {}
    por_zona = {}
    for zona in (1, 2, 3):
        n = netas[ZONAS_CMF == zona]
        compensado = min(n[n > 0].sum(), -n[n < 0].sum())
        cargo[f"zona {zona}"] = AJUSTE_HORIZONTAL_CMF[f"zona {zona}"] * compensado
        por_zona[zona] = n.sum()
    for a, b in ((1, 2), (2, 3), (1, 3)):
        clave = f"zonas {a} y {b}"
        if por_zona[a] * por_zona[b] < 0:
            compensado = min(abs(por_zona[a]), abs(por_zona[b]))
            cargo[clave] = AJUSTE_HORIZONTAL_CMF[clave] * compensado
            por_zona[a] -= np.sign(por_zona[a]) * compensado
            por_zona[b] -= np.sign(por_zona[b]) * compensado
        else:
            cargo[clave] = 0.0
    return cargo


def riesgo_general_tasa_cmf(posiciones: pd.DataFrame, metodo: str = "vencimiento") -> dict:
    """Cargo por riesgo general de tasa de interés del numeral 3.1.2, en la unidad de los valores.

    ``posiciones`` tiene las columnas ``moneda`` (CLP, UR o MX), ``valor`` (positivo
    si es activo), ``plazo`` (vencimiento residual o próxima fijación, en años) y,
    para el método de duración, ``duracion`` (duración modificada en años). Una
    columna opcional ``banda`` fija la banda a mano, como en los ejemplos de la CMF.

    - Vencimiento: cada valor se pondera por el PRM de su banda y moneda.
    - Duración: cada valor se multiplica por su duración modificada y por el
      cambio de tasa de la banda donde cae esa duración.

    Devuelve la posición neta ponderada, el ajuste vertical, los ajustes
    horizontales, el cargo total y la escalera por moneda y banda.
    """
    if metodo not in AJUSTE_VERTICAL_CMF:
        raise ValueError("metodo debe ser 'vencimiento' o 'duracion'.")
    p = posiciones.copy()
    if "banda" not in p:
        p["banda"] = banda_cmf(p["plazo"] if metodo == "vencimiento" else p["duracion"])
    if metodo == "vencimiento":
        p["ponderado"] = [PRM_CMF[m][b] * v for m, b, v in zip(p["moneda"], p["banda"], p["valor"])]
    else:
        p["ponderado"] = [CAMBIO_TASA_CMF[m][b] * d * v for m, b, d, v in zip(p["moneda"], p["banda"], p["duracion"], p["valor"])]
    beta = AJUSTE_VERTICAL_CMF[metodo]
    escalera, neta, vertical, horizontal = [], 0.0, 0.0, {}
    for moneda, grupo in p.groupby("moneda"):
        activos = np.zeros(13)
        pasivos = np.zeros(13)
        np.add.at(activos, grupo["banda"].to_numpy(), grupo["ponderado"].clip(lower=0).to_numpy())
        np.add.at(pasivos, grupo["banda"].to_numpy(), (-grupo["ponderado"]).clip(lower=0).to_numpy())
        netas = activos - pasivos
        neta += abs(netas.sum())
        vertical += beta * np.minimum(activos, pasivos).sum()
        for clave, valor in _ajuste_horizontal(netas).items():
            horizontal[clave] = horizontal.get(clave, 0.0) + valor
        escalera.append(pd.DataFrame({"moneda": moneda, "banda": BANDAS_CMF, "zona": ZONAS_CMF, "activos": activos,
                                      "pasivos": pasivos, "neta": netas}))
    total_horizontal = sum(horizontal.values())
    return {"posición neta": neta, "ajuste vertical": vertical, "ajuste horizontal": total_horizontal,
            "cargo": neta + vertical + total_horizontal, "detalle horizontal": horizontal,
            "escalera": pd.concat(escalera, ignore_index=True) if escalera else pd.DataFrame()}


def riesgo_moneda_cmf(netas_por_moneda: dict, oro: float = 0.0) -> float:
    """Cargo por moneda extranjera (numeral 3.2): el mayor entre las posiciones largas y cortas ponderadas, más el oro."""
    largos = sum((0.08 if m in CANASTA_1_CMF else 0.12) * max(v, 0.0) for m, v in netas_por_moneda.items())
    cortos = sum((0.08 if m in CANASTA_1_CMF else 0.12) * max(-v, 0.0) for m, v in netas_por_moneda.items())
    return max(largos, cortos) + 0.08 * abs(oro)


def griegas_dolar(cartera, mercado: Mercado, paso_relativo: float = 1e-4, paso_vol: float = 1e-4) -> dict:
    """Delta y gamma respecto del dólar (en pesos) y vega (por unidad de volatilidad), por diferencias centrales."""
    s = mercado.dolar
    arriba = _valor(cartera, replace(mercado, dolar=s * (1 + paso_relativo)))
    abajo = _valor(cartera, replace(mercado, dolar=s * (1 - paso_relativo)))
    base = _valor(cartera, mercado)
    h = s * paso_relativo
    griegas = {"delta": (arriba - abajo) / (2 * h), "gamma": (arriba + abajo - 2 * base) / h ** 2}
    if mercado.volatilidad is not None:
        v_arriba = _valor(cartera, replace(mercado, volatilidad=mercado.volatilidad + paso_vol))
        v_abajo = _valor(cartera, replace(mercado, volatilidad=mercado.volatilidad - paso_vol))
        griegas["vega"] = (v_arriba - v_abajo) / (2 * paso_vol)
    else:
        griegas["vega"] = 0.0
    return griegas


def cargos_delta_plus_cmf(opciones, mercado: Mercado, prm: float = 0.08) -> dict:
    """Cargos gamma y vega del método delta-plus (numeral 3.5.2) para opciones de dólar.

    Impacto gamma = ½ · gamma · VU², con VU = valor del subyacente por su PRM; solo
    cuentan los impactos netos negativos. Impacto vega = vega por un cambio de 25% de
    la volatilidad, en la dirección que hace perder a cada opción.
    """
    gamma_neto, vega_total, delta_ponderada = 0.0, 0.0, 0.0
    for posicion in opciones:
        g = griegas_dolar([posicion], mercado)
        # Con VU = nocional·dólar·PRM y la gamma respecto del valor del subyacente, el nocional se cancela.
        gamma_neto += 0.5 * g["gamma"] * (mercado.dolar * prm) ** 2
        vega_total += abs(g["vega"]) * 0.25 * mercado.volatilidad
        delta_ponderada += g["delta"] * mercado.dolar
    return {"posición delta ponderada": delta_ponderada, "gamma": abs(min(gamma_neto, 0.0)), "vega": vega_total}


def capital_cmf(cartera, mercado: Mercado, metodo: str = "vencimiento", especifico: float = 0.0) -> dict:
    """Capital del modelo estándar simplificado de la CMF para una cartera de tasas y dólar.

    ``especifico`` es el cargo por riesgo específico, que depende del emisor y se
    calcula aparte con ``prm_especifico_cmf``. Las opciones se tratan con el método
    delta-plus: su delta se suma a la posición en dólares y sus cargos gamma y vega
    se agregan directo.
    """
    opciones = [p for p in cartera if any(isinstance(pata, PataOpcionDolar) for pata in p.patas)]
    lineales = [p for p in cartera if p not in opciones]
    tasa = riesgo_general_tasa_cmf(posiciones_cmf(lineales, mercado), metodo)
    posicion_dolar = griegas_dolar(lineales, mercado)["delta"] * mercado.dolar
    delta_plus = cargos_delta_plus_cmf(opciones, mercado) if opciones else {"posición delta ponderada": 0.0, "gamma": 0.0,
                                                                            "vega": 0.0}
    posicion_dolar += delta_plus["posición delta ponderada"]
    componentes = {
        "tasa: posición neta": tasa["posición neta"],
        "tasa: ajuste vertical": tasa["ajuste vertical"],
        "tasa: ajuste horizontal": tasa["ajuste horizontal"],
        "tasa: riesgo específico": especifico,
        "moneda extranjera": riesgo_moneda_cmf({"USD": posicion_dolar}),
        "opciones: gamma": delta_plus["gamma"],
        "opciones: vega": delta_plus["vega"],
    }
    total = sum(componentes.values())
    return {"componentes": componentes, "capital": total, "APRM": FACTOR_APR * total, "tasa": tasa,
            "posición en dólares": posicion_dolar}


# =========================================================================================
# Método estándar de FRTB: método basado en sensibilidades (MAR21)
# =========================================================================================

PLAZOS_GIRR = np.array([0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30])
PONDERADORES_GIRR = np.array([1.7, 1.7, 1.6, 1.3, 1.2, 1.1, 1.1, 1.1, 1.1, 1.1]) / 100
PONDERADOR_INFLACION = 0.016
THETA_GIRR, PISO_RHO_GIRR, RHO_INFLACION, GAMMA_GIRR = 0.03, 0.40, 0.40, 0.50
MONEDAS_ESPECIFICADAS = {"EUR", "USD", "GBP", "AUD", "JPY", "SEK", "CAD"}

PLAZOS_CSR = np.array([0.5, 1, 3, 5, 10])
PONDERADORES_CSR = {1: 0.005, 2: 0.010, 3: 0.050, 4: 0.030, 5: 0.030, 6: 0.020, 7: 0.015, 8: 0.025, 9: 0.020,
                    10: 0.040, 11: 0.120, 12: 0.070, 13: 0.085, 14: 0.055, 15: 0.050, 16: 0.120, 17: 0.015, 18: 0.050}
RHO_CSR_NOMBRE, RHO_CSR_PLAZO, RHO_CSR_BASE = 0.35, 0.65, 0.999

PONDERADOR_FX, GAMMA_FX = 0.15, 0.60
PARES_ESPECIFICADOS = {"EUR", "JPY", "GBP", "AUD", "CAD", "CHF", "MXN", "CNY", "NZD", "RUB", "HKD", "SGD", "TRY", "KRW",
                       "SEK", "ZAR", "INR", "NOK", "BRL"}

PLAZOS_VEGA = np.array([0.5, 1, 3, 5, 10])
HORIZONTE_VEGA = {"GIRR": 60, "CSR": 120, "FX": 40}
CURVATURA_GIRR = 0.017

PONDERADORES_DRC = {"AAA": 0.005, "AA": 0.02, "A": 0.03, "BBB": 0.06, "BB": 0.15, "B": 0.30, "CCC": 0.50,
                    "sin calificación": 0.15, "incumplimiento": 1.0}
LGD_DRC = {"acciones": 1.0, "deuda no preferente": 1.0, "deuda preferente": 0.75, "bono cubierto": 0.25}
RRAO = {"subyacente exótico": 0.01, "otro riesgo residual": 0.001}
ESCENARIOS = ("bajo", "medio", "alto")


def ponderador_vega(clase: str) -> float:
    """Ponderador de vega: 55% por la raíz del horizonte de liquidez sobre diez días, con tope de 100%."""
    return min(0.55 * np.sqrt(HORIZONTE_VEGA[clase] / 10), 1.0)


def carpa(plazos, k: int):
    """Función triangular por plazo: vale uno en ``plazos[k]``, cae linealmente a cero en los plazos vecinos y es
    plana antes del primero y después del último. Las carpas de todos los plazos suman uno en cualquier plazo, así
    que la suma de las sensibilidades por plazo es la sensibilidad a un movimiento paralelo."""
    plazos = np.asarray(plazos, dtype=float)
    unitario = np.zeros(len(plazos))
    unitario[k] = 1.0
    return lambda t: np.interp(np.asarray(t, dtype=float), plazos, unitario)


class CurvaChocada:
    """Curva cuya tasa cero continua se desplaza según una función del plazo."""

    def __init__(self, base, choque):
        self.base, self.choque = base, choque

    def factor(self, t):
        t = np.asarray(t, dtype=float)
        resultado = np.asarray(self.base.factor(t)) * np.exp(-self.choque(t) * t)
        return float(resultado) if np.ndim(resultado) == 0 else resultado


def chocar(mercado: Mercado, curvas: dict | None = None, spreads: dict | None = None, dolar: float = 0.0,
           volatilidad: float = 0.0) -> Mercado:
    """Mercado con choques: ``curvas`` y ``spreads`` mapean cada curva o spread a una función del plazo que da el
    desplazamiento en decimales; ``dolar`` es un cambio relativo y ``volatilidad``, uno absoluto."""
    nuevas = dict(mercado.curvas)
    for moneda, funcion in (curvas or {}).items():
        nuevas[moneda] = CurvaChocada(mercado.curvas[moneda], funcion)
    nuevos_spreads = dict(mercado.spreads)
    for nombre, funcion in (spreads or {}).items():
        base = mercado.spreads[nombre]
        nuevos_spreads[nombre] = (lambda t, base=base, funcion=funcion:
                                  (base(t) if callable(base) else base) + funcion(t))
    vol = None if mercado.volatilidad is None else mercado.volatilidad + volatilidad
    return replace(mercado, curvas=nuevas, spreads=nuevos_spreads, dolar=mercado.dolar * (1 + dolar), volatilidad=vol)


def sensibilidades_girr(cartera, mercado: Mercado, cubetas: dict | None = None, inflacion: dict | None = None) -> pd.DataFrame:
    """Sensibilidades delta de tasa de interés (MAR21.19): cambio de valor por un punto base, dividido por 0,0001.

    ``cubetas`` mapea cada moneda de FRTB a las curvas que se mueven juntas con la
    curva libre de riesgo nominal. Por defecto la cubeta CLP mueve las curvas en
    pesos y en UF: con la inflación constante, un alza de la tasa nominal sube
    también la tasa real. ``inflacion`` mapea la cubeta a la curva real cuyo
    factor de inflación se mide: un alza de un punto base de la inflación baja la
    tasa real un punto base con la nominal fija.
    """
    cubetas = cubetas or {"CLP": ("CLP", "UF"), "USD": ("USD",)}
    inflacion = {"CLP": "UF"} if inflacion is None else inflacion
    base = _valor(cartera, mercado)
    filas = []
    for cubeta, curvas in cubetas.items():
        for k, plazo in enumerate(PLAZOS_GIRR):
            funcion = carpa(PLAZOS_GIRR, k)
            choque = {c: (lambda t, f=funcion: PUNTO_BASE * f(t)) for c in curvas}
            filas.append({"cubeta": cubeta, "factor": f"{plazo:g}", "plazo": plazo,
                          "sensibilidad": (_valor(cartera, chocar(mercado, curvas=choque)) - base) / PUNTO_BASE})
        if cubeta in inflacion:
            choque = {inflacion[cubeta]: lambda t: -PUNTO_BASE * np.ones_like(np.asarray(t, dtype=float))}
            filas.append({"cubeta": cubeta, "factor": "inflación", "plazo": np.nan,
                          "sensibilidad": (_valor(cartera, chocar(mercado, curvas=choque)) - base) / PUNTO_BASE})
    return pd.DataFrame(filas)


def sensibilidades_csr(cartera, mercado: Mercado, emisores: dict) -> pd.DataFrame:
    """Sensibilidades delta de spread de crédito (MAR21.20) por emisor y plazo.

    ``emisores`` mapea el nombre de cada spread del mercado a un par (emisor, cubeta).
    Los spreads de un mismo emisor se suman plazo a plazo.
    """
    base = _valor(cartera, mercado)
    filas = []
    for spread, (emisor, cubeta) in emisores.items():
        for k, plazo in enumerate(PLAZOS_CSR):
            funcion = carpa(PLAZOS_CSR, k)
            chocado = chocar(mercado, spreads={spread: lambda t, f=funcion: PUNTO_BASE * f(t)})
            filas.append({"cubeta": cubeta, "emisor": emisor, "plazo": plazo,
                          "sensibilidad": (_valor(cartera, chocado) - base) / PUNTO_BASE})
    tabla = pd.DataFrame(filas)
    return tabla.groupby(["cubeta", "emisor", "plazo"], as_index=False)["sensibilidad"].sum()


def sensibilidad_fx(cartera, mercado: Mercado) -> float:
    """Sensibilidad delta al dólar (MAR21.24): cambio de valor por un alza de 1% del tipo de cambio, dividido por 0,01."""
    return (_valor(cartera, chocar(mercado, dolar=0.01)) - _valor(cartera, mercado)) / 0.01


def sensibilidades_vega_fx(cartera, mercado: Mercado) -> pd.DataFrame:
    """Sensibilidad vega (MAR21.25): vega de cada opción por su volatilidad implícita, repartida entre los plazos
    de vencimiento de la opción por interpolación lineal."""
    filas = []
    for posicion in cartera:
        for pata in posicion.patas:
            if not isinstance(pata, PataOpcionDolar):
                continue
            vencimiento = (pata.vencimiento - mercado.fecha).days / 365
            vega = griegas_dolar([posicion], mercado)["vega"]
            for k, plazo in enumerate(PLAZOS_VEGA):
                peso = float(carpa(PLAZOS_VEGA, k)(vencimiento))
                if peso > 0:
                    filas.append({"cubeta": "USD", "plazo": plazo, "sensibilidad": peso * vega * mercado.volatilidad})
    tabla = pd.DataFrame(filas, columns=["cubeta", "plazo", "sensibilidad"])
    return tabla.groupby(["cubeta", "plazo"], as_index=False)["sensibilidad"].sum()


def escenario_correlacion(rho, escenario: str):
    """Correlación en los escenarios de MAR21.6: alto = min(1,25ρ, 1); bajo = max(2ρ − 1, 0,75ρ)."""
    rho = np.asarray(rho, dtype=float)
    if escenario == "medio":
        return rho
    if escenario == "alto":
        return np.minimum(1.25 * rho, 1.0)
    if escenario == "bajo":
        return np.maximum(2 * rho - 1, 0.75 * rho)
    raise ValueError(f"Escenario desconocido: {escenario}")


def _con_escenario(matriz: np.ndarray, escenario: str) -> np.ndarray:
    ajustada = escenario_correlacion(matriz, escenario)
    np.fill_diagonal(ajustada, 1.0)
    return ajustada


def capital_cubeta(ponderadas, correlacion) -> tuple[float, float]:
    """Posición de riesgo de una cubeta, K_b = raíz(máx(0, WSᵀ ρ WS)), y la suma de sensibilidades ponderadas S_b."""
    ws = np.asarray(ponderadas, dtype=float)
    return float(np.sqrt(max(ws @ np.asarray(correlacion) @ ws, 0.0))), float(ws.sum())


def agregar_cubetas(k, s, gamma) -> float:
    """Agregación entre cubetas (MAR21.4(5)): raíz(Σ K_b² + Σ_b Σ_c≠b γ_bc S_b S_c).

    Si la suma es negativa se usa la especificación alternativa, con cada S_b
    acotado entre −K_b y K_b.
    """
    k, s = np.asarray(k, dtype=float), np.asarray(s, dtype=float)
    g = np.array(gamma, dtype=float) * np.ones((len(k), len(k)))
    np.fill_diagonal(g, 0.0)
    total = np.sum(k ** 2) + s @ g @ s
    if total < 0:
        s = np.clip(s, -k, k)
        total = np.sum(k ** 2) + s @ g @ s
    return float(np.sqrt(max(total, 0.0)))


def correlacion_girr(plazos) -> np.ndarray:
    """Correlación entre factores de una cubeta GIRR. ``plazos`` lleva NaN para el factor de inflación.

    Entre plazos de una misma curva: máx(exp(−θ·|Tk − Tl| / mín(Tk, Tl)), 40%), con θ = 3%.
    Entre la inflación y cualquier plazo: 40%.
    """
    t = np.asarray(plazos, dtype=float)
    n = len(t)
    rho = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.isnan(t[i]) or np.isnan(t[j]):
                rho[i, j] = RHO_INFLACION
            else:
                rho[i, j] = max(np.exp(-THETA_GIRR * abs(t[i] - t[j]) / min(t[i], t[j])), PISO_RHO_GIRR)
    return rho


def capital_delta_girr(sens: pd.DataFrame, escenario: str = "medio", raiz_dos: bool = True,
                       moneda_local: str = "CLP") -> dict:
    """Capital delta de tasa de interés. Con ``raiz_dos``, los ponderadores de las monedas especificadas y de la
    moneda local se dividen por raíz de dos (MAR21.44)."""
    k, s, detalle = [], [], {}
    for cubeta, grupo in sens.groupby("cubeta", sort=False):
        plazos = grupo["plazo"].to_numpy(dtype=float)
        rw = np.where(np.isnan(plazos), PONDERADOR_INFLACION,
                      np.interp(np.nan_to_num(plazos, nan=1.0), PLAZOS_GIRR, PONDERADORES_GIRR))
        if raiz_dos and (cubeta in MONEDAS_ESPECIFICADAS or cubeta == moneda_local):
            rw = rw / np.sqrt(2)
        ws = grupo["sensibilidad"].to_numpy() * rw
        kb, sb = capital_cubeta(ws, _con_escenario(correlacion_girr(plazos), escenario))
        k.append(kb)
        s.append(sb)
        detalle[cubeta] = {"K": kb, "S": sb, "ponderadas": pd.Series(ws, index=grupo["factor"].to_numpy())}
    gamma = escenario_correlacion(GAMMA_GIRR, escenario)
    return {"capital": agregar_cubetas(k, s, gamma) if k else 0.0, "cubetas": detalle}


def capital_delta_csr(sens: pd.DataFrame, escenario: str = "medio") -> dict:
    """Capital delta de spread de crédito no securitizado para las cubetas 1 a 15, con correlaciones de nombre,
    plazo y base. Entre cubetas distintas se usa la correlación de calificación (50% entre grado de inversión y
    alto rendimiento) por la de sector, simplificada aquí a una sola cubeta por emisor."""
    k, s, detalle = [], [], {}
    for cubeta, grupo in sens.groupby("cubeta"):
        rw = PONDERADORES_CSR[int(cubeta)]
        ws = grupo["sensibilidad"].to_numpy() * rw
        nombres, plazos = grupo["emisor"].to_numpy(), grupo["plazo"].to_numpy()
        n = len(ws)
        rho = np.ones((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    rho[i, j] = ((1.0 if nombres[i] == nombres[j] else RHO_CSR_NOMBRE)
                                 * (1.0 if plazos[i] == plazos[j] else RHO_CSR_PLAZO))
        kb, sb = capital_cubeta(ws, _con_escenario(rho, escenario))
        k.append(kb)
        s.append(sb)
        detalle[cubeta] = {"K": kb, "S": sb}
    if len(k) > 1:
        raise NotImplementedError("La agregación entre cubetas de spread no está programada: basta una cubeta.")
    return {"capital": k[0] if k else 0.0, "cubetas": detalle}


def capital_delta_fx(sens_por_moneda: dict, escenario: str = "medio", raiz_dos: bool = False) -> dict:
    """Capital delta de moneda extranjera: 15% de cada sensibilidad, correlación de 60% entre pares (MAR21.86 a 21.89)."""
    ws = np.array([s * PONDERADOR_FX / (np.sqrt(2) if raiz_dos and m in PARES_ESPECIFICADOS else 1.0)
                   for m, s in sens_por_moneda.items()])
    k, s = np.abs(ws), ws
    return {"capital": agregar_cubetas(k, s, escenario_correlacion(GAMMA_FX, escenario)) if len(ws) else 0.0,
            "ponderadas": dict(zip(sens_por_moneda, ws))}


def capital_vega_fx(sens: pd.DataFrame, escenario: str = "medio") -> dict:
    """Capital vega de moneda extranjera: ponderador de 100% y correlación entre vencimientos de opción
    exp(−1%·|Tk − Tl| / mín(Tk, Tl)) (MAR21.92 a 21.94)."""
    if sens.empty:
        return {"capital": 0.0}
    k, s = [], []
    for _, grupo in sens.groupby("cubeta"):
        ws = grupo["sensibilidad"].to_numpy() * ponderador_vega("FX")
        t = grupo["plazo"].to_numpy(dtype=float)
        rho = np.minimum(np.exp(-0.01 * np.abs(t[:, None] - t[None, :]) / np.minimum(t[:, None], t[None, :])), 1.0)
        kb, sb = capital_cubeta(ws, _con_escenario(rho, escenario))
        k.append(kb)
        s.append(sb)
    return {"capital": agregar_cubetas(k, s, escenario_correlacion(GAMMA_FX, escenario))}


def riesgo_curvatura(posiciones, mercado: Mercado, arriba: Mercado, abajo: Mercado, delta_por_unidad: float,
                     ponderador: float) -> tuple[float, float]:
    """CVR⁺ y CVR⁻ de MAR21.5(2): la pérdida ante el choque de curvatura, más allá de lo que ya explica la delta.

    CVR⁺ = −Σ [V(x + RW) − V(x) − RW·s] y CVR⁻ = −Σ [V(x − RW) − V(x) + RW·s].
    """
    base = _valor(posiciones, mercado)
    cvr_arriba = -(_valor(posiciones, arriba) - base - ponderador * delta_por_unidad)
    cvr_abajo = -(_valor(posiciones, abajo) - base + ponderador * delta_por_unidad)
    return float(cvr_arriba), float(cvr_abajo)


def capital_curvatura(cvr: dict, gamma: float, escenario: str = "medio") -> dict:
    """Capital de curvatura con un factor por cubeta, como en GIRR (toda la curva de una moneda) y en FX (un par).

    Dentro de la cubeta, K_b = máx(máx(CVR⁺, 0), máx(CVR⁻, 0)). Entre cubetas se usa
    γ² y la función ψ, que anula el término cruzado si ambas cubetas tienen signo
    negativo (MAR21.5(3) y (4), MAR21.101).
    """
    if not cvr:
        return {"capital": 0.0, "cubetas": {}}
    k, s = [], []
    for arriba, abajo in cvr.values():
        k_arriba, k_abajo = max(arriba, 0.0), max(abajo, 0.0)
        elegido = arriba if (k_arriba > k_abajo or (k_arriba == k_abajo and arriba > abajo)) else abajo
        k.append(max(k_arriba, k_abajo))
        s.append(elegido)
    k, s = np.array(k), np.array(s)
    g = escenario_correlacion(gamma ** 2, escenario)
    total = np.sum(k ** 2)
    for i in range(len(k)):
        for j in range(len(k)):
            if i != j and not (s[i] < 0 and s[j] < 0):
                total += g * s[i] * s[j]
    return {"capital": float(np.sqrt(max(total, 0.0))), "cubetas": dict(zip(cvr, k))}


def tiene_opcionalidad(posicion) -> bool:
    return any(isinstance(pata, PataOpcionDolar) for pata in posicion.patas)


def capital_sbm(cartera, mercado: Mercado, emisores: dict, raiz_dos: bool = True) -> dict:
    """Método basado en sensibilidades: delta, vega y curvatura de tasa (GIRR), spread (CSR) y dólar (FX), en los
    tres escenarios de correlación. El capital es el mayor de los tres totales (MAR21.7)."""
    girr = sensibilidades_girr(cartera, mercado)
    csr = sensibilidades_csr(cartera, mercado, emisores) if emisores else pd.DataFrame()
    fx = {"USD": sensibilidad_fx(cartera, mercado)}
    vega = sensibilidades_vega_fx(cartera, mercado)
    opciones = [p for p in cartera if tiene_opcionalidad(p)]
    cvr_fx, cvr_girr = {}, {}
    if opciones:
        s_fx = sensibilidad_fx(opciones, mercado)
        cvr_fx["USD"] = riesgo_curvatura(opciones, mercado, chocar(mercado, dolar=PONDERADOR_FX),
                                         chocar(mercado, dolar=-PONDERADOR_FX), s_fx, PONDERADOR_FX)
        girr_opciones = sensibilidades_girr(opciones, mercado)
        for cubeta, curvas in {"CLP": ("CLP", "UF"), "USD": ("USD",)}.items():
            delta = girr_opciones.loc[(girr_opciones["cubeta"] == cubeta) & girr_opciones["plazo"].notna(),
                                      "sensibilidad"].sum()
            plano = lambda signo: {c: (lambda t, signo=signo: signo * CURVATURA_GIRR * np.ones_like(np.asarray(t, float)))
                                   for c in curvas}
            cvr_girr[cubeta] = riesgo_curvatura(opciones, mercado, chocar(mercado, curvas=plano(1)),
                                                chocar(mercado, curvas=plano(-1)), delta, CURVATURA_GIRR)
    tabla = {}
    for escenario in ESCENARIOS:
        tabla[escenario] = {
            "GIRR delta": capital_delta_girr(girr, escenario, raiz_dos)["capital"],
            "CSR delta": capital_delta_csr(csr, escenario)["capital"] if len(csr) else 0.0,
            "FX delta": capital_delta_fx(fx, escenario)["capital"],
            "FX vega": capital_vega_fx(vega, escenario)["capital"],
            "GIRR curvatura": capital_curvatura(cvr_girr, GAMMA_GIRR, escenario)["capital"],
            "FX curvatura": capital_curvatura(cvr_fx, GAMMA_FX, escenario)["capital"],
        }
    tabla = pd.DataFrame(tabla)
    totales = tabla.sum()
    return {"por escenario": tabla, "totales": totales, "escenario": totales.idxmax(), "capital": float(totales.max()),
            "sensibilidades": {"GIRR": girr, "CSR": csr, "FX": fx, "vega": vega, "CVR FX": cvr_fx, "CVR GIRR": cvr_girr}}


# --- Cargo por incumplimiento (MAR22) y riesgo residual (MAR23) -------------------------


def jtd(nocional: float, valor: float, lgd: float, plazo: float = 1.0) -> float:
    """Pérdida bruta por incumplimiento de una posición (MAR22.11 a 22.18).

    Larga: máx(LGD·nocional + P&G, 0). Corta: mín(LGD·nocional + P&G, 0), con el
    nocional negativo. P&G = valor de mercado − nocional. Las posiciones de menos de
    un año se escalan por su plazo, con un piso de tres meses.
    """
    bruto = lgd * nocional + (valor - nocional)
    escala = min(max(plazo, 0.25), 1.0)
    return escala * (max(bruto, 0.0) if nocional >= 0 else min(bruto, 0.0))


def capital_drc(exposiciones: pd.DataFrame, ponderador_soberano: float | None = None) -> dict:
    """Cargo por incumplimiento de no securitizaciones.

    ``exposiciones`` tiene ``emisor``, ``cubeta`` (empresas, soberanos o gobiernos
    locales), ``calificacion`` (clave de ``PONDERADORES_DRC``) y ``jtd``. Se netea por
    emisor, se calcula la razón de beneficio de cobertura HBR = largos / (largos +
    |cortos|) y DRC_b = máx(Σ RW·largos − HBR·Σ RW·|cortos|, 0). No hay compensación
    entre cubetas. ``ponderador_soberano`` reemplaza el ponderador de los soberanos,
    por ejemplo 0, que MAR22.7 permite por discreción nacional.
    """
    netos = exposiciones.groupby(["cubeta", "emisor", "calificacion"], as_index=False)["jtd"].sum()
    netos["ponderador"] = netos["calificacion"].map(PONDERADORES_DRC)
    if ponderador_soberano is not None:
        netos.loc[netos["cubeta"] == "soberanos", "ponderador"] = ponderador_soberano
    por_cubeta = {}
    for cubeta, grupo in netos.groupby("cubeta"):
        largos = grupo["jtd"].clip(lower=0)
        cortos = (-grupo["jtd"]).clip(lower=0)
        hbr = largos.sum() / (largos.sum() + cortos.sum()) if (largos.sum() + cortos.sum()) > 0 else 0.0
        por_cubeta[cubeta] = max((grupo["ponderador"] * largos).sum() - hbr * (grupo["ponderador"] * cortos).sum(), 0.0)
    return {"capital": float(sum(por_cubeta.values())), "cubetas": por_cubeta, "netos": netos}


def capital_rrao(nocionales: dict) -> float:
    """Recargo por riesgo residual: 1% del nocional bruto con subyacente exótico y 0,1% con otros riesgos residuales."""
    return sum(RRAO[tipo] * abs(monto) for tipo, monto in nocionales.items())


# =========================================================================================
# Escenarios históricos y Expected Shortfall de modelos internos (MAR33)
# =========================================================================================

HORIZONTES_LIQUIDEZ = (10, 20, 40, 60, 120)


def ceros_historicos(swap_pesos: pd.DataFrame, swap_uf: pd.DataFrame, tesoro: pd.DataFrame, ruta=None) -> pd.DataFrame:
    """Tasas cero continuas de los nodos de las curvas en pesos, UF y dólares, día a día.

    Cada día se construyen las tres curvas con el mismo método que
    ``cartera.construir_mercado``, así que cada columna es un factor de riesgo
    que un escenario puede mover. Toma unos minutos; si ``ruta`` existe se lee de
    ahí y, si no, se calcula y se guarda en esa ruta.
    """
    from pathlib import Path

    from cuantbanca import curvas

    if ruta is not None and Path(ruta).exists():
        return pd.read_csv(ruta, index_col=0, parse_dates=True)
    dias = swap_pesos.dropna().index.intersection(swap_uf.dropna().index)
    tesoro = tesoro.reindex(tesoro.index.union(dias)).ffill().reindex(dias)
    plazos = {k: curvas.leer_plazo(k)[0] / (12 if curvas.leer_plazo(k)[1] == "m" else 365) for k in tesoro.columns}
    filas = {}
    for dia in dias:
        fecha = dia.date()
        pesos = curvas.curva_swap_camara(fecha, (swap_pesos.loc[dia] / 100).to_dict())
        reajustable = curvas.curva_swap_camara(fecha, (swap_uf.loc[dia] / 100).to_dict())
        dolar = curvas.bootstrap([curvas.bono_par_tesoro(plazos[k], tesoro.loc[dia, k] / 100) for k in tesoro.columns],
                                 fecha=fecha)
        filas[dia] = np.concatenate([pesos.ceros_nodos, reajustable.ceros_nodos, dolar.ceros_nodos])
    columnas = ([f"CLP {k}" for k in swap_pesos.columns] + [f"UF {k}" for k in swap_uf.columns]
                + [f"USD {k}" for k in tesoro.columns])
    tabla = pd.DataFrame.from_dict(filas, orient="index", columns=columnas)
    tabla.index.name = "fecha"
    if ruta is not None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        tabla.to_csv(ruta, float_format="%.10f")
    return tabla


def derivada_log_factor(curva, tiempos) -> np.ndarray:
    """Derivada del logaritmo del factor de descuento en cada plazo respecto de la tasa cero de cada nodo.

    Con interpolación log-lineal de los factores, ln DF(t) es lineal en los ln DF de
    los nodos vecinos, así que un choque a las tasas cero de los nodos se traslada
    exactamente a cualquier plazo. Después del último nodo, la tasa cero se mantiene.
    """
    if curva.metodo != "loglineal_factores":
        raise ValueError("La traslación exacta de choques requiere interpolación log-lineal de factores.")
    t = np.atleast_1d(np.asarray(tiempos, dtype=float))
    nodos = curva.tiempos
    rejilla = np.concatenate([[0.0], nodos])
    matriz = np.zeros((len(t), len(nodos)))
    for j, tj in enumerate(t):
        if tj >= nodos[-1]:
            matriz[j, -1] = -tj
            continue
        i = np.searchsorted(rejilla, tj, side="right") - 1
        w = (tj - rejilla[i]) / (rejilla[i + 1] - rejilla[i])
        if i >= 1:
            matriz[j, i - 1] = -(1 - w) * nodos[i - 1]
        matriz[j, i] = -w * nodos[i]
    return matriz


class ValorizadorEscenarios:
    """Revaloriza una cartera ante miles de escenarios sin reconstruir curvas.

    Un escenario mueve las tasas cero de los nodos de cada curva, los spreads, el
    logaritmo del dólar y la volatilidad. Las patas fijas se revalorizan con sus
    flujos; las patas cámara no dependen de las curvas; las opciones de dólar se
    revalorizan con Garman-Kohlhagen. La UF se mantiene, porque se conoce con
    anticipación. Con curvas log-lineales el resultado es idéntico a reconstruir el
    mercado en cada escenario.
    """

    def __init__(self, cartera, mercado: Mercado):
        self.mercado = mercado
        self.constante = 0.0
        self.fijas, self.opciones = [], []
        for posicion in cartera:
            for pata in posicion.patas:
                if isinstance(pata, PataFija):
                    tiempos, montos = pata.flujos_pendientes(mercado.fecha)
                    if len(tiempos) == 0:
                        continue
                    curva = mercado.curvas[pata.moneda]
                    descuento = np.asarray(curva.factor(tiempos)) * montos
                    if pata.spread:
                        descuento = descuento * np.exp(-mercado.spreads[pata.spread] * tiempos)
                    self.fijas.append({"moneda": pata.moneda, "spread": pata.spread, "tiempos": tiempos,
                                       "base": descuento, "derivada": derivada_log_factor(curva, tiempos)})
                elif isinstance(pata, PataCamara):
                    self.constante += pata.valor(mercado)
                elif isinstance(pata, PataOpcionDolar):
                    plazo = (pata.vencimiento - mercado.fecha).days / 365
                    if plazo <= 0:
                        continue
                    self.opciones.append({"pata": pata, "plazo": plazo,
                                          "clp": (mercado.curvas["CLP"].factor(plazo),
                                                  derivada_log_factor(mercado.curvas["CLP"], plazo)[0]),
                                          "usd": (mercado.curvas["USD"].factor(plazo),
                                                  derivada_log_factor(mercado.curvas["USD"], plazo)[0])})

    def valores(self, choques: dict, n: int | None = None) -> np.ndarray:
        """Valor de la cartera en cada escenario.

        ``choques`` mapea 'CLP', 'UF' y 'USD' a matrices (escenarios × nodos) de cambios
        en las tasas cero; el nombre de cada spread a un vector de cambios; 'dolar' a
        cambios logarítmicos y 'volatilidad' a cambios absolutos. Lo que falta no se mueve.
        """
        if n is None:
            n = len(next(iter(choques.values())))
        m = self.mercado
        log_dolar = np.asarray(choques.get("dolar", np.zeros(n)), dtype=float)
        conversion = {"CLP": np.ones(n), "UF": np.full(n, m.uf), "USD": m.dolar * np.exp(log_dolar)}
        total = np.full(n, self.constante)
        for pata in self.fijas:
            exponente = np.zeros((n, len(pata["tiempos"])))
            if pata["moneda"] in choques:
                exponente += np.asarray(choques[pata["moneda"]]) @ pata["derivada"].T
            if pata["spread"] and pata["spread"] in choques:
                exponente -= np.outer(choques[pata["spread"]], pata["tiempos"])
            total += conversion[pata["moneda"]] * (np.exp(exponente) @ pata["base"])
        vol = m.volatilidad + np.asarray(choques.get("volatilidad", np.zeros(n)), dtype=float) if self.opciones else None
        for op in self.opciones:
            pata, plazo = op["pata"], op["plazo"]
            df_clp = op["clp"][0] * np.exp(np.asarray(choques["CLP"]) @ op["clp"][1] if "CLP" in choques else np.zeros(n))
            df_usd = op["usd"][0] * np.exp(np.asarray(choques["USD"]) @ op["usd"][1] if "USD" in choques else np.zeros(n))
            forward = conversion["USD"] * df_usd / df_clp
            desviacion = np.maximum(vol, 1e-6) * np.sqrt(plazo)
            d1 = (np.log(forward / pata.precio_ejercicio) + desviacion ** 2 / 2) / desviacion
            d2 = d1 - desviacion
            if pata.tipo == "call":
                unitario = df_clp * (forward * stats.norm.cdf(d1) - pata.precio_ejercicio * stats.norm.cdf(d2))
            else:
                unitario = df_clp * (pata.precio_ejercicio * stats.norm.cdf(-d2) - forward * stats.norm.cdf(-d1))
            total += pata.nocional_usd * unitario
        return total


def expected_shortfall(resultados, nivel: float = 0.975) -> float:
    """ES histórico: pérdida promedio en los escenarios iguales o peores que el VaR al nivel dado."""
    r = np.asarray(resultados, dtype=float)
    umbral = np.quantile(r, 1 - nivel)
    return float(-r[r <= umbral].mean())


def es_horizontes_liquidez(es_por_horizonte: dict, base: int = 10) -> float:
    """ES ajustado por liquidez (MAR33.4): raíz(ES_T(P)² + Σ_j≥2 (ES_T(P, j)·raíz((LH_j − LH_j−1)/T))²).

    ``es_por_horizonte`` mapea cada horizonte LH_j al ES a diez días con choques solo
    en los factores de horizonte mayor o igual que LH_j.
    """
    horizontes = sorted(es_por_horizonte)
    total = es_por_horizonte[horizontes[0]] ** 2
    for anterior, actual in zip(horizontes[:-1], horizontes[1:]):
        total += (es_por_horizonte[actual] * np.sqrt((actual - anterior) / base)) ** 2
    return float(np.sqrt(total))


def imcc(es_total: float, es_por_clase: dict, rho: float = 0.5) -> float:
    """Capital de modelo interno (MAR33.15): ρ·ES sin restricciones + (1 − ρ)·Σ ES por clase de riesgo."""
    return rho * es_total + (1 - rho) * sum(es_por_clase.values())


def multiplicador_backtesting(excepciones: int) -> float:
    """Multiplicador del capital de modelos internos según las excepciones del VaR al 99% en 250 días (MAR32, tabla 1)."""
    if excepciones <= 4:
        return 1.50
    return {5: 1.70, 6: 1.76, 7: 1.83, 8: 1.88, 9: 1.92}.get(int(excepciones), 2.00)


def mesa_elegible(excepciones_99: int, excepciones_975: int) -> bool:
    """Una mesa pierde el modelo interno con más de 12 excepciones al 99% o más de 30 al 97,5% en 12 meses (MAR32)."""
    return excepciones_99 <= 12 and excepciones_975 <= 30


def capital_modelo_interno(imcc_serie: pd.Series, ses_serie: pd.Series | float = 0.0, multiplicador: float = 1.5,
                           ventana: int = 60) -> pd.Series:
    """Capital diario: máx(IMCC_t−1 + SES_t−1; m·promedio de 60 días de IMCC + promedio de SES) (MAR33.41)."""
    ses = ses_serie if isinstance(ses_serie, pd.Series) else pd.Series(ses_serie, index=imcc_serie.index)
    anterior = imcc_serie.shift(1) + ses.shift(1)
    promedio = multiplicador * imcc_serie.shift(1).rolling(ventana).mean() + ses.shift(1).rolling(ventana).mean()
    return pd.concat([anterior, promedio], axis=1).max(axis=1, skipna=False)
