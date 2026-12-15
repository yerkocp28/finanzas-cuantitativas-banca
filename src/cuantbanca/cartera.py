"""Valorización de una cartera de tesorería y explicación de su resultado diario.

Una posición se compone de patas:

- Una **pata fija** es una lista de flujos en pesos, UF o dólares. Se descuenta
  con la curva de su moneda y, si es un bono, con un spread sobre esa curva.
- Una **pata cámara** es la pata flotante de un swap promedio cámara. Si la
  misma curva proyecta y descuenta, vale su nocional multiplicado por la
  capitalización del índice cámara desde el último pago. Por eso no tiene
  sensibilidad a la curva: su resultado es devengo puro.
- Una **pata de opción** es una opción europea sobre el dólar, valorizada con
  Garman-Kohlhagen con las curvas en pesos y en dólares y la volatilidad del
  mercado.

El mercado de un día reúne las curvas, los spreads de los bonos, la UF, el dólar
y el índice cámara. Los factores de riesgo son la tasa cero de cada nodo de cada
curva, el spread de cada bono y el dólar. Las sensibilidades se calculan
moviendo un factor a la vez hacia arriba y hacia abajo.

Los montos están en millones de su moneda y los valores, en millones de pesos.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from cuantbanca import curvas
from cuantbanca.calendario import ajustar, calendario_pagos, sumar_meses

PUNTO_BASE = 1e-4


def _a_fecha(fecha) -> date:
    return pd.Timestamp(fecha).date()


# --- Mercado ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Mercado:
    """Estado del mercado en una fecha de valorización.

    ``curvas`` y ``nodos`` van por moneda (CLP, UF, USD); ``nodos`` nombra los
    plazos de cada curva. ``spreads`` son spreads continuos en decimales; un spread
    también puede ser una función del plazo en años, para desplazarlo por tramos.
    ``uf`` y ``dolar`` están en pesos, e ``icp`` es la serie del índice cámara.
    ``volatilidad`` es la volatilidad implícita anual del dólar, solo necesaria si
    la cartera tiene opciones.
    """

    fecha: date
    curvas: dict
    nodos: dict
    spreads: dict
    uf: float
    dolar: float
    icp: pd.Series
    volatilidad: float | None = None

    def conversion(self, moneda: str) -> float:
        return {"CLP": 1.0, "UF": self.uf, "USD": self.dolar}[moneda]

    def icp_en(self, fecha) -> float:
        return float(self.icp.asof(pd.Timestamp(fecha)))

    def factores(self) -> list[tuple]:
        """Factores de riesgo: (curva, moneda, nodo), (spread, nombre), (dolar,) y, si hay, (volatilidad,)."""
        lista = [("curva", moneda, k) for moneda in self.curvas for k in range(len(self.curvas[moneda].tiempos))]
        lista += [("spread", nombre) for nombre in self.spreads]
        lista.append(("dolar",))
        return lista + ([("volatilidad",)] if self.volatilidad is not None else [])

    def nombre_factor(self, factor: tuple) -> str:
        if factor[0] == "curva":
            return f"{factor[1]} {self.nodos[factor[1]][factor[2]]}"
        if factor[0] == "spread":
            return f"spread {factor[1]}"
        return "volatilidad" if factor[0] == "volatilidad" else "dólar"

    def desplazar(self, factor: tuple, cantidad: float) -> "Mercado":
        """El mismo mercado con un factor movido: tasas y spreads en decimales, dólar en pesos."""
        if factor[0] == "curva":
            moneda, k = factor[1], factor[2]
            curva = self.curvas[moneda]
            nuevos = curva.factores.copy()
            nuevos[k] *= np.exp(-cantidad * curva.tiempos[k])
            return replace(self, curvas={**self.curvas, moneda: curvas.Curva(curva.tiempos, nuevos, curva.metodo, curva.fecha)})
        if factor[0] == "spread":
            return replace(self, spreads={**self.spreads, factor[1]: self.spreads[factor[1]] + cantidad})
        if factor[0] == "dolar":
            return replace(self, dolar=self.dolar + cantidad)
        if factor[0] == "volatilidad":
            return replace(self, volatilidad=self.volatilidad + cantidad)
        raise ValueError(f"Factor desconocido: {factor}")


# --- Patas y posiciones ---------------------------------------------------------------


@dataclass(frozen=True)
class PataFija:
    """Flujos conocidos en una moneda. ``spread`` nombra el spread del bono, si lo tiene."""

    fechas: tuple
    montos: tuple
    moneda: str = "CLP"
    spread: str | None = None

    def flujos_pendientes(self, fecha) -> tuple[np.ndarray, np.ndarray]:
        """Plazos en años act/365 y montos de los flujos posteriores a la fecha."""
        f = _a_fecha(fecha)
        pendientes = [(d, m) for d, m in zip(self.fechas, self.montos) if d > f]
        if not pendientes:
            return np.array([]), np.array([])
        return (np.array([(d - f).days / 365 for d, _ in pendientes]), np.array([m for _, m in pendientes], dtype=float))

    def valor_en_moneda(self, mercado: Mercado) -> float:
        tiempos, montos = self.flujos_pendientes(mercado.fecha)
        if len(tiempos) == 0:
            return 0.0
        descuento = np.asarray(mercado.curvas[self.moneda].factor(tiempos))
        if self.spread:
            spread = mercado.spreads[self.spread]
            spread = spread(tiempos) if callable(spread) else spread
            descuento = descuento * np.exp(-spread * tiempos)
        return float(np.dot(montos, descuento))

    def valor(self, mercado: Mercado) -> float:
        return self.valor_en_moneda(mercado) * mercado.conversion(self.moneda)

    def pagado(self, desde, hasta, mercado: Mercado) -> float:
        d0, d1 = _a_fecha(desde), _a_fecha(hasta)
        return sum(m for d, m in zip(self.fechas, self.montos) if d0 < d <= d1) * mercado.conversion(self.moneda)


@dataclass(frozen=True)
class PataCamara:
    """Pata flotante sobre el índice cámara, con el nocional en pesos al vencimiento.

    ``nocional`` es positivo si se recibe. ``fechas`` incluye el inicio y cada pago.
    """

    nocional: float
    fechas: tuple

    def valor(self, mercado: Mercado) -> float:
        f = mercado.fecha
        if f >= self.fechas[-1]:
            return 0.0
        if f < self.fechas[0]:
            raise ValueError("La pata cámara aún no comienza.")
        inicio_periodo = max(d for d in self.fechas[:-1] if d <= f)
        return self.nocional * mercado.icp_en(f) / mercado.icp_en(inicio_periodo)

    def pagado(self, desde, hasta, mercado: Mercado) -> float:
        d0, d1 = _a_fecha(desde), _a_fecha(hasta)
        total = 0.0
        for k in range(1, len(self.fechas)):
            if d0 < self.fechas[k] <= d1:
                capitalizacion = mercado.icp_en(self.fechas[k]) / mercado.icp_en(self.fechas[k - 1])
                total += self.nocional * (capitalizacion - 1)
                if k == len(self.fechas) - 1:
                    total += self.nocional
        return total


@dataclass(frozen=True)
class PataOpcionDolar:
    """Opción europea sobre el dólar, compensada en pesos al vencimiento, valorizada con Garman-Kohlhagen.

    ``nocional_usd`` en millones de dólares, positivo si el banco compra la opción
    y negativo si la vende. ``precio_ejercicio`` en pesos por dólar. El forward
    sale de las curvas en pesos y en dólares, y la volatilidad, del mercado.
    """

    vencimiento: date
    precio_ejercicio: float
    nocional_usd: float
    tipo: str = "call"

    def valor_unitario(self, mercado: Mercado) -> float:
        """Valor en pesos de la opción sobre un dólar."""
        plazo = (self.vencimiento - mercado.fecha).days / 365
        if plazo <= 0:
            return 0.0
        descuento_pesos = mercado.curvas["CLP"].factor(plazo)
        forward = mercado.dolar * mercado.curvas["USD"].factor(plazo) / descuento_pesos
        desviacion = mercado.volatilidad * np.sqrt(plazo)
        d1 = (np.log(forward / self.precio_ejercicio) + desviacion ** 2 / 2) / desviacion
        d2 = d1 - desviacion
        if self.tipo == "call":
            return float(descuento_pesos * (forward * stats.norm.cdf(d1) - self.precio_ejercicio * stats.norm.cdf(d2)))
        return float(descuento_pesos * (self.precio_ejercicio * stats.norm.cdf(-d2) - forward * stats.norm.cdf(-d1)))

    def valor(self, mercado: Mercado) -> float:
        return self.nocional_usd * self.valor_unitario(mercado)

    def pagado(self, desde, hasta, mercado: Mercado) -> float:
        if not (_a_fecha(desde) < self.vencimiento <= _a_fecha(hasta)):
            return 0.0
        diferencia = mercado.dolar - self.precio_ejercicio
        return self.nocional_usd * max(diferencia if self.tipo == "call" else -diferencia, 0.0)


@dataclass(frozen=True)
class Posicion:
    nombre: str
    patas: tuple

    def valor(self, mercado: Mercado) -> float:
        return sum(p.valor(mercado) for p in self.patas)

    def pagado(self, desde, hasta, mercado: Mercado) -> float:
        return sum(p.pagado(desde, hasta, mercado) for p in self.patas)


def bono(nombre: str, inicio, anios: int, cupon: float, nominal: float, moneda: str, spread: str) -> Posicion:
    """Bono bullet con cupón semestral de cupon/2 sobre el nominal, como los BCP y BTU."""
    inicio = _a_fecha(inicio)
    fechas = calendario_pagos(inicio, sumar_meses(inicio, 12 * anios), 6)[1:]
    montos = [nominal * cupon / 2] * len(fechas)
    montos[-1] += nominal
    return Posicion(nombre, (PataFija(tuple(fechas), tuple(montos), moneda, spread),))


def swap_camara(nombre: str, inicio, plazo: str, tasa: float, nocional: float, paga_fija: bool = True) -> Posicion:
    """Swap promedio cámara en pesos con las convenciones de ``curvas.swap_camara``."""
    flujos = curvas.swap_camara(_a_fecha(inicio), plazo, tasa)
    signo = -1.0 if paga_fija else 1.0
    fija = PataFija(tuple(flujos.fechas[1:]), tuple(signo * nocional * flujos.montos), "CLP")
    return Posicion(nombre, (fija, PataCamara(-signo * nocional, tuple(flujos.fechas))))


def swap_uf_camara(nombre: str, inicio, plazo: str, tasa_uf: float, nocional_uf: float, uf_inicio: float,
                   paga_uf: bool = True) -> Posicion:
    """Swap de tasa fija en UF contra cámara en pesos, con intercambio de nocionales al vencimiento.

    El nocional en pesos es el nocional en UF por la UF del inicio.
    """
    flujos = curvas.swap_camara(_a_fecha(inicio), plazo, tasa_uf)
    signo = -1.0 if paga_uf else 1.0
    fija = PataFija(tuple(flujos.fechas[1:]), tuple(signo * nocional_uf * flujos.montos), "UF")
    return Posicion(nombre, (fija, PataCamara(-signo * nocional_uf * uf_inicio, tuple(flujos.fechas))))


def deposito_plazo(nombre: str, inicio, dias: int, tasa: float, monto: float) -> Posicion:
    """Depósito a plazo emitido por el banco: un pasivo con interés simple en base 360."""
    inicio = _a_fecha(inicio)
    vencimiento = ajustar(inicio + timedelta(days=dias))
    pago = monto * (1 + tasa * (vencimiento - inicio).days / 360)
    return Posicion(nombre, (PataFija((vencimiento,), (-pago,), "CLP"),))


def forward_dolar(nombre: str, inicio, meses: int, precio: float, nocional_usd: float, vende: bool = True) -> Posicion:
    """Forward de dólar con entrega: el banco vende (o compra) dólares a un precio pactado en pesos."""
    vencimiento = ajustar(sumar_meses(_a_fecha(inicio), meses))
    signo = 1.0 if vende else -1.0
    pesos = PataFija((vencimiento,), (signo * nocional_usd * precio,), "CLP")
    dolares = PataFija((vencimiento,), (-signo * nocional_usd,), "USD")
    return Posicion(nombre, (pesos, dolares))


def opcion_dolar(nombre: str, inicio, meses: int, precio_ejercicio: float, nocional_usd: float, tipo: str = "call",
                 compra: bool = False) -> Posicion:
    """Opción europea de dólar compensada en pesos. Por defecto el banco la vende, como a un importador que se cubre."""
    vencimiento = ajustar(sumar_meses(_a_fecha(inicio), meses))
    signo = 1.0 if compra else -1.0
    return Posicion(nombre, (PataOpcionDolar(vencimiento, precio_ejercicio, signo * nocional_usd, tipo),))


# --- Construcción del mercado ---------------------------------------------------------


def tasa_interpolada(tasas: pd.Series, plazo: float) -> float:
    """Tasa de un plazo, interpolada linealmente entre los plazos con dato; plana fuera de ellos."""
    validas = tasas.dropna()
    return float(np.interp(plazo, validas.index.to_numpy(dtype=float), validas.to_numpy(dtype=float)))


def precio_con_tir(pata: PataFija, fecha, tir: float) -> float:
    """Precio de los flujos pendientes con la convención chilena: tasa anual compuesta en base 365."""
    tiempos, montos = pata.flujos_pendientes(fecha)
    return float(np.sum(montos / (1 + tir) ** tiempos))


def calibrar_spread(pata: PataFija, curva, fecha, tir: float) -> float:
    """Spread continuo sobre la curva que reproduce el precio de mercado del bono (z-spread)."""
    tiempos, montos = pata.flujos_pendientes(fecha)
    precio = precio_con_tir(pata, fecha, tir)
    descuento = np.asarray(curva.factor(tiempos))
    return brentq(lambda s: float(np.dot(montos, descuento * np.exp(-s * tiempos))) - precio, -0.5, 0.5, xtol=1e-14)


def construir_mercado(fecha, swap_pesos: dict, swap_uf: dict, tesoro: dict, uf: float, dolar: float, icp: pd.Series,
                      bonos: dict | None = None) -> Mercado:
    """Mercado de una fecha a partir de cotizaciones en decimales.

    ``tesoro`` mapea plazos como '6m' o '2a' a rendimientos par del Tesoro de EE.UU.
    ``bonos`` mapea el nombre de cada spread a la pata del bono y a las tasas de
    mercado por plazo en años; el spread se calibra a la tasa de su plazo restante.
    """
    fecha = _a_fecha(fecha)
    curva_pesos = curvas.curva_swap_camara(fecha, swap_pesos)
    curva_uf = curvas.curva_swap_camara(fecha, swap_uf)
    plazos_tesoro = {k: curvas.leer_plazo(k)[0] / (12 if curvas.leer_plazo(k)[1] == "m" else 365) for k in tesoro}
    curva_usd = curvas.bootstrap([curvas.bono_par_tesoro(plazos_tesoro[k], tesoro[k]) for k in tesoro], fecha=fecha)
    spreads = {}
    for nombre, (pata, tasas) in (bonos or {}).items():
        curva = {"CLP": curva_pesos, "UF": curva_uf}[pata.moneda]
        plazo_restante = (pata.fechas[-1] - fecha).days / 365
        spreads[nombre] = calibrar_spread(pata, curva, fecha, tasa_interpolada(tasas, plazo_restante))
    nodos = {"CLP": list(swap_pesos), "UF": list(swap_uf), "USD": list(tesoro)}
    return Mercado(fecha, {"CLP": curva_pesos, "UF": curva_uf, "USD": curva_usd}, nodos, spreads, uf, dolar, icp)


# --- Valorización, sensibilidades y explicación del resultado ------------------------


def valorizar(cartera: list[Posicion], mercado: Mercado) -> pd.Series:
    """Valor de cada posición, en millones de pesos."""
    return pd.Series({p.nombre: p.valor(mercado) for p in cartera}, name="valor")


def sensibilidades(cartera: list[Posicion], mercado: Mercado) -> pd.DataFrame:
    """Delta y gamma de la cartera respecto de cada factor, por diferencias centrales.

    Para tasas y spreads, la delta es el cambio de valor por un punto base y la
    gamma, el cambio de esa delta por punto base. Para el dólar, por un peso.
    """
    base = sum(p.valor(mercado) for p in cartera)
    filas = {}
    for factor in mercado.factores():
        paso = 1.0 if factor[0] == "dolar" else PUNTO_BASE
        arriba = sum(p.valor(mercado.desplazar(factor, paso)) for p in cartera)
        abajo = sum(p.valor(mercado.desplazar(factor, -paso)) for p in cartera)
        filas[mercado.nombre_factor(factor)] = {"delta": (arriba - abajo) / 2, "gamma": arriba + abajo - 2 * base}
    return pd.DataFrame(filas).T


def hessiano(cartera: list[Posicion], mercado: Mercado, factores: list[tuple]) -> pd.DataFrame:
    """Segundas derivadas cruzadas entre factores de tasa o spread, por punto base al cuadrado.

    La gamma de ``sensibilidades`` es solo la diagonal de esta matriz. Cuando dos
    factores se mueven juntos, como la curva y el spread de un bono, los términos
    cruzados pueden ser tan grandes como los diagonales.
    """
    valor = lambda m: sum(p.valor(m) for p in cartera)
    base = valor(mercado)
    n = len(factores)
    matriz = np.zeros((n, n))
    for i in range(n):
        arriba, abajo = mercado.desplazar(factores[i], PUNTO_BASE), mercado.desplazar(factores[i], -PUNTO_BASE)
        matriz[i, i] = valor(arriba) + valor(abajo) - 2 * base
        for j in range(i + 1, n):
            mas_mas = valor(arriba.desplazar(factores[j], PUNTO_BASE))
            menos_menos = valor(abajo.desplazar(factores[j], -PUNTO_BASE))
            mas_menos = valor(arriba.desplazar(factores[j], -PUNTO_BASE))
            menos_mas = valor(abajo.desplazar(factores[j], PUNTO_BASE))
            matriz[i, j] = matriz[j, i] = (mas_mas + menos_menos - mas_menos - menos_mas) / 4
    nombres = [mercado.nombre_factor(f) for f in factores]
    return pd.DataFrame(matriz, index=nombres, columns=nombres)


def cambios_de_factores(antes: Mercado, despues: Mercado) -> pd.Series:
    """Movimiento de cada factor entre dos mercados de la misma fecha: tasas en puntos base, dólar en pesos."""
    if antes.fecha != despues.fecha:
        raise ValueError("Los dos mercados deben tener la misma fecha de valorización.")
    cambios = {}
    for factor in antes.factores():
        if factor[0] == "curva":
            moneda, k = factor[1], factor[2]
            if not np.isclose(antes.curvas[moneda].tiempos[k], despues.curvas[moneda].tiempos[k]):
                raise ValueError("Los nodos de las curvas no coinciden.")
            cambio = (despues.curvas[moneda].ceros_nodos[k] - antes.curvas[moneda].ceros_nodos[k]) / PUNTO_BASE
        elif factor[0] == "spread":
            cambio = (despues.spreads[factor[1]] - antes.spreads[factor[1]]) / PUNTO_BASE
        else:
            cambio = despues.dolar - antes.dolar
        cambios[antes.nombre_factor(factor)] = cambio
    return pd.Series(cambios, name="cambio")


def explicar_dia(cartera: list[Posicion], ayer: Mercado, hoy_con_cotizaciones_de_ayer: Mercado, hoy: Mercado) -> dict:
    """Descompone el resultado de un día.

    - **Tiempo:** pasar de ayer a hoy sin que se muevan las cotizaciones, la UF ni
      el dólar. Incluye el devengo, el roll-down y el índice cámara.
    - **Reajuste UF:** la variación de la UF del día, que se conoce de antemano.
    - **Mercado:** el movimiento de cotizaciones, spreads y dólar, con revaluación completa.

    Las tres partes suman el resultado total, que incluye los flujos pagados en el día.
    Además entrega las sensibilidades en el punto de partida del movimiento de
    mercado y los cambios de cada factor, para explicarlo con sensibilidades.
    """
    v_ayer = sum(p.valor(ayer) for p in cartera)
    pagos = sum(p.pagado(ayer.fecha, hoy.fecha, hoy) for p in cartera)
    v_tiempo = sum(p.valor(hoy_con_cotizaciones_de_ayer) for p in cartera)
    base = replace(hoy_con_cotizaciones_de_ayer, uf=hoy.uf)
    v_base = sum(p.valor(base) for p in cartera)
    v_hoy = sum(p.valor(hoy) for p in cartera)
    return {
        "total": v_hoy + pagos - v_ayer,
        "tiempo": v_tiempo + pagos - v_ayer,
        "reajuste UF": v_base - v_tiempo,
        "mercado": v_hoy - v_base,
        "sensibilidades": sensibilidades(cartera, base),
        "cambios": cambios_de_factores(base, hoy),
        "valor": v_hoy,
    }


ZONAS_PLA = {"verde": (0.80, 0.09), "roja": (0.70, 0.12)}


def prueba_atribucion(hpl, rtpl) -> dict:
    """Prueba de atribución de resultados de FRTB entre el resultado hipotético y el teórico del modelo de riesgo.

    Usa la correlación de Spearman y el estadístico de Kolmogorov-Smirnov. Zona
    verde: correlación sobre 0,80 y KS bajo 0,09. Zona roja: correlación bajo 0,70
    o KS sobre 0,12. Ámbar en otro caso.
    """
    hpl, rtpl = np.asarray(hpl, dtype=float), np.asarray(rtpl, dtype=float)
    correlacion = float(stats.spearmanr(hpl, rtpl).statistic)
    ks = float(stats.ks_2samp(hpl, rtpl).statistic)
    if correlacion > ZONAS_PLA["verde"][0] and ks < ZONAS_PLA["verde"][1]:
        zona = "verde"
    elif correlacion < ZONAS_PLA["roja"][0] or ks > ZONAS_PLA["roja"][1]:
        zona = "roja"
    else:
        zona = "ámbar"
    return {"spearman": correlacion, "ks": ks, "zona": zona}
