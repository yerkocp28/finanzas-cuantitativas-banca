"""Curvas de descuento: bootstrapping exacto, interpolación y Nelson-Siegel-Svensson.

Una curva queda definida por nodos (t, DF) y por un método para interpolar entre
ellos. El plazo t está en años act/365 desde la fecha de valorización y DF es el
factor de descuento. El bootstrapping elige cada DF para que su instrumento de
mercado valga exactamente su precio.

Métodos de interpolación, los mismos de QuantLib contra los que se validan:

- ``lineal_cero``: lineal en la tasa cero continua (``PiecewiseLinearZero``).
- ``loglineal_factores``: lineal en el logaritmo del factor de descuento, lo que
  equivale a una tasa forward constante entre nodos (``PiecewiseLogLinearDiscount``).
- ``cubica_natural_cero``: spline cúbico natural en la tasa cero
  (``PiecewiseNaturalCubicZero``).

Igual que en QuantLib, la tasa cero en t = 0 es la del primer nodo. Después del
último nodo la tasa cero se mantiene constante.

Las tasas van en decimales: 0,05 es 5%.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize

from cuantbanca.calendario import ajustar, calendario_pagos, fracciones, sumar_meses

METODOS = ("lineal_cero", "loglineal_factores", "cubica_natural_cero")
NOMBRES_METODOS = {
    "lineal_cero": "Lineal en tasas cero",
    "loglineal_factores": "Forward constante",
    "cubica_natural_cero": "Spline cúbico natural",
}

# Supuestos de convención del swap promedio cámara (SPC), en pesos y en UF.
CONVENCION_SWAP_CAMARA = {
    "base": "act/360",                  # intereses lineales sobre días corridos
    "ajuste": "siguiente_modificado",   # fechas en días hábiles de Chile
    "meses_cupon": 6,                   # pagos semestrales sobre 18 meses
    "bullet_hasta_meses": 18,           # un solo pago al vencimiento hasta 18 meses
}


# --- La curva -------------------------------------------------------------------------


class Curva:
    """Curva de descuento interpolada entre nodos.

    Parameters
    ----------
    tiempos : array
        Plazos de los nodos en años, estrictamente crecientes y positivos.
    factores : array
        Factor de descuento en cada nodo.
    metodo : str
        Uno de ``METODOS``.
    fecha : date, opcional
        Fecha de valorización, solo informativa.
    """

    def __init__(self, tiempos, factores, metodo: str = "loglineal_factores", fecha: date | None = None):
        t = np.asarray(tiempos, dtype=float)
        df = np.asarray(factores, dtype=float)
        if metodo not in METODOS:
            raise ValueError(f"Método desconocido: {metodo}. Opciones: {METODOS}")
        if t.ndim != 1 or t.shape != df.shape or len(t) == 0:
            raise ValueError("tiempos y factores deben ser vectores del mismo largo.")
        if t[0] <= 0 or np.any(np.diff(t) <= 0):
            raise ValueError("Los plazos deben ser positivos y estrictamente crecientes.")
        if np.any(df <= 0):
            raise ValueError("Los factores de descuento deben ser positivos.")
        self.tiempos, self.factores, self.metodo, self.fecha = t, df, metodo, fecha
        ceros = -np.log(df) / t
        self._t = np.concatenate([[0.0], t])
        if metodo == "loglineal_factores":
            self._y = np.concatenate([[0.0], np.log(df)])
        else:
            self._y = np.concatenate([[ceros[0]], ceros])
        self._spline = (CubicSpline(self._t, self._y, bc_type="natural")
                        if metodo == "cubica_natural_cero" and len(self._t) > 2 else None)
        self._cero_final = ceros[-1]

    def __repr__(self) -> str:
        return f"Curva({NOMBRES_METODOS[self.metodo]}, {len(self.tiempos)} nodos hasta {self.tiempos[-1]:.2f} años)"

    @property
    def ceros_nodos(self) -> np.ndarray:
        """Tasa cero continua en cada nodo."""
        return -np.log(self.factores) / self.tiempos

    def _cero_interpolado(self, t: np.ndarray) -> np.ndarray:
        if self._spline is not None:
            return self._spline(t)
        return np.interp(t, self._t, self._y)

    def _log_factor(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        dentro = np.clip(t, 0.0, self._t[-1])
        if self.metodo == "loglineal_factores":
            log_df = np.interp(dentro, self._t, self._y)
        else:
            log_df = -self._cero_interpolado(dentro) * dentro
        return np.where(t > self._t[-1], -self._cero_final * t, log_df)

    def factor(self, t):
        """Factor de descuento en el plazo t, en años."""
        resultado = np.exp(self._log_factor(t))
        return float(resultado) if np.ndim(resultado) == 0 else resultado

    def cero(self, t):
        """Tasa cero con capitalización continua."""
        t = np.asarray(t, dtype=float)
        seguro = np.where(t > 0, t, 1.0)
        resultado = np.where(t > 0, -self._log_factor(seguro) / seguro, self.ceros_nodos[0])
        return float(resultado) if np.ndim(resultado) == 0 else resultado

    def forward_instantaneo(self, t):
        """Tasa forward instantánea continua: f(t) = −d ln DF(t) / dt."""
        t = np.asarray(t, dtype=float)
        dentro = np.clip(t, 0.0, self._t[-1])
        if self.metodo == "loglineal_factores":
            tramo = np.clip(np.searchsorted(self._t, dentro, side="right") - 1, 0, len(self._t) - 2)
            pendiente = (self._y[tramo + 1] - self._y[tramo]) / (self._t[tramo + 1] - self._t[tramo])
            f = -pendiente
        elif self._spline is not None:
            f = self._spline(dentro) + dentro * self._spline(dentro, 1)
        else:
            tramo = np.clip(np.searchsorted(self._t, dentro, side="right") - 1, 0, len(self._t) - 2)
            pendiente = (self._y[tramo + 1] - self._y[tramo]) / (self._t[tramo + 1] - self._t[tramo])
            f = self._y[tramo] + pendiente * (dentro - self._t[tramo]) + dentro * pendiente
        resultado = np.where(t > self._t[-1], self._cero_final, f)
        return float(resultado) if np.ndim(resultado) == 0 else resultado

    def forward(self, t1, t2, base_dias: float = 365.0):
        """Tasa forward simple entre t1 y t2. Con ``base_dias=360`` queda en base act/360."""
        t1, t2 = np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)
        dias = (t2 - t1) * 365.0
        resultado = (np.asarray(self.factor(t1)) / np.asarray(self.factor(t2)) - 1) * base_dias / dias
        return float(resultado) if np.ndim(resultado) == 0 else resultado

    def desplazar(self, puntos_base: float) -> "Curva":
        """La misma curva con todas las tasas cero desplazadas en paralelo.

        Con los tres métodos el desplazamiento es exacto en todo plazo, no solo en
        los nodos, porque cada interpolación reproduce una función lineal.
        """
        factores = self.factores * np.exp(-puntos_base / 10_000 * self.tiempos)
        return Curva(self.tiempos, factores, self.metodo, self.fecha)


# --- Instrumentos -----------------------------------------------------------------------


@dataclass(frozen=True)
class Instrumento:
    """Flujos de un instrumento de mercado por unidad de nocional.

    ``tiempos`` en años act/365 desde la fecha de valorización, ``montos`` con el
    nocional incluido en el último flujo y ``precio`` el valor presente que la
    curva debe reproducir.
    """

    nombre: str
    tiempos: np.ndarray
    montos: np.ndarray
    precio: float = 1.0
    tasa: float = float("nan")
    fechas: tuple = field(default=(), compare=False)

    @property
    def vencimiento(self) -> float:
        return float(self.tiempos[-1])

    def valor(self, curva) -> float:
        """Valor presente con cualquier objeto que tenga un método ``factor(t)``."""
        return float(np.dot(self.montos, curva.factor(self.tiempos)))


def instrumento_tasa_fija(fecha_valor, fechas, tasa: float, base: str = "act/360", nombre: str = "") -> Instrumento:
    """Instrumento que paga intereses simples en cada fecha y el nocional al final, valorado a la par.

    ``fechas`` incluye la fecha de inicio, que aquí coincide con la de valorización.
    Si el inicio es la fecha de valorización y el instrumento vale su nocional,
    ese mismo flujo describe un depósito, un bono a la par o la pata fija de un
    swap más su nocional.
    """
    fechas = [ajustar(f, "sin_ajuste") for f in fechas]
    devengo = np.diff(fracciones(fechas[0], fechas, base))
    tiempos = fracciones(fecha_valor, fechas[1:], "act/365")
    montos = tasa * devengo
    montos[-1] += 1.0
    return Instrumento(nombre, tiempos, montos, 1.0, tasa, tuple(fechas))


def leer_plazo(etiqueta: str) -> tuple[int, str]:
    """Convierte '90d', '6m' o '2a' en (cantidad, unidad), con unidad 'd' (días) o 'm' (meses)."""
    coincidencia = re.fullmatch(r"\s*(\d+)\s*([dma])\s*", etiqueta.lower())
    if not coincidencia:
        raise ValueError(f"Plazo no reconocido: {etiqueta}. Ejemplos válidos: 90d, 6m, 2a.")
    cantidad, unidad = int(coincidencia.group(1)), coincidencia.group(2)
    return (cantidad * 12, "m") if unidad == "a" else (cantidad, unidad)


def swap_camara(fecha_valor, plazo: str, tasa: float, convencion: dict | None = None) -> Instrumento:
    """Swap promedio cámara representado como bono a la par.

    Cuando la misma curva descuenta y proyecta el ICP, la pata flotante con su
    nocional al vencimiento vale exactamente el nocional. Un swap a la par
    cumple entonces que la pata fija más el nocional final también vale el
    nocional, la misma ecuación de un bono a la par. Las convenciones están en
    ``CONVENCION_SWAP_CAMARA``.
    """
    c = {**CONVENCION_SWAP_CAMARA, **(convencion or {})}
    fecha_valor = ajustar(fecha_valor, "sin_ajuste")
    cantidad, unidad = leer_plazo(plazo)
    if unidad == "d":
        vencimiento = fecha_valor + timedelta(days=cantidad)
        meses = cantidad / 30.4375
    else:
        vencimiento = sumar_meses(fecha_valor, cantidad)
        meses = cantidad
    if meses <= c["bullet_hasta_meses"]:
        fechas = [fecha_valor, ajustar(vencimiento, c["ajuste"])]
    else:
        fechas = calendario_pagos(fecha_valor, vencimiento, c["meses_cupon"], c["ajuste"])
    return instrumento_tasa_fija(fecha_valor, fechas, tasa, c["base"], nombre=f"SPC {plazo}")


def bono_par_tesoro(plazo_anios: float, tasa: float) -> Instrumento:
    """Bono del Tesoro de EE.UU. a la par, con cupón semestral igual al rendimiento par.

    Los plazos de hasta seis meses son letras: un solo flujo, con rendimiento
    equivalente a un bono de capitalización semestral. Los plazos se miden en
    años exactos, sin calendario: basta para comparar curvas.
    """
    if plazo_anios <= 0.5 + 1e-9:
        tiempos = np.array([plazo_anios])
        montos = np.array([(1 + tasa / 2) ** (2 * plazo_anios)])
    else:
        n = int(round(plazo_anios * 2))
        tiempos = np.arange(1, n + 1) / 2
        montos = np.full(n, tasa / 2)
        montos[-1] += 1.0
    return Instrumento(f"Tesoro {plazo_anios:g} años", tiempos, montos, 1.0, tasa)


# --- Bootstrapping ----------------------------------------------------------------------


def bootstrap(instrumentos: list[Instrumento], metodo: str = "loglineal_factores", fecha: date | None = None,
              tolerancia: float = 1e-14, max_pasadas: int = 100) -> Curva:
    """Construye la curva que reprecia exactamente cada instrumento.

    Se resuelve un nodo por instrumento, en orden de vencimiento. Con
    interpolaciones locales, como la lineal y la log-lineal, el valor de un
    instrumento depende solo de los nodos anteriores y una pasada basta. El
    spline es global: mover un nodo cambia la curva en todos los tramos, así que
    el procedimiento se repite hasta que los nodos dejan de moverse, como hace el
    bootstrap iterativo de QuantLib.
    """
    ordenados = sorted(instrumentos, key=lambda ins: ins.vencimiento)
    t = np.array([ins.vencimiento for ins in ordenados])
    if np.any(np.diff(t) <= 0):
        raise ValueError("Dos instrumentos vencen en la misma fecha; la curva necesita un nodo por plazo.")
    df = np.exp(-0.03 * t)
    es_global = metodo == "cubica_natural_cero"
    for pasada in range(max_pasadas):
        anterior = df.copy()
        for i, ins in enumerate(ordenados):
            n = len(t) if (es_global and pasada > 0) else i + 1

            def error(x, i=i, ins=ins, n=n):
                prueba = df[:n].copy()
                prueba[i] = x
                return ins.valor(Curva(t[:n], prueba, metodo)) - ins.precio

            df[i] = brentq(error, 1e-6, 5.0, xtol=1e-16, rtol=1e-15, maxiter=200)
        if not es_global or np.max(np.abs(df - anterior)) < tolerancia:
            return Curva(t, df, metodo, fecha)
    raise RuntimeError(f"El bootstrap no convergió en {max_pasadas} pasadas.")


def curva_swap_camara(fecha_valor, cotizaciones: dict[str, float], metodo: str = "loglineal_factores") -> Curva:
    """Curva desde tasas swap promedio cámara en decimales, por ejemplo {'90d': 0.045, '2a': 0.048}."""
    instrumentos = [swap_camara(fecha_valor, plazo, tasa) for plazo, tasa in cotizaciones.items()]
    return bootstrap(instrumentos, metodo, fecha=ajustar(fecha_valor, "sin_ajuste"))


def tasa_par(curva, instrumento_unitario: Instrumento) -> float:
    """Tasa fija que hace valer el nocional a un instrumento nuevo, dada la curva.

    ``instrumento_unitario`` se construye con tasa 1, de modo que sus montos son
    las fracciones de devengo más el nocional final.
    """
    df_final = curva.factor(instrumento_unitario.vencimiento)
    anualidad = instrumento_unitario.valor(curva) - df_final
    return float((1 - df_final) / anualidad)


# --- Nelson-Siegel-Svensson -------------------------------------------------------------


def cargas_svensson(plazos, tau1: float, tau2: float) -> np.ndarray:
    """Cargas de nivel, pendiente y las dos curvaturas de Svensson (1994)."""
    m = np.maximum(np.asarray(plazos, dtype=float), 1e-10)
    x1, x2 = m / tau1, m / tau2
    pendiente = (1 - np.exp(-x1)) / x1
    curvatura1 = pendiente - np.exp(-x1)
    curvatura2 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return np.column_stack([np.ones_like(m), pendiente, curvatura1, curvatura2])


def curva_svensson(parametros: dict[str, float], plazos) -> np.ndarray:
    """Tasa cero continua de Svensson, en las mismas unidades que los beta.

    Es la forma que publica la Reserva Federal para la curva del Tesoro
    (Gürkaynak, Sack y Wright, 2007) y el BCE para la curva del área del euro.
    """
    beta = np.array([parametros[f"beta{k}"] for k in range(4)])
    return cargas_svensson(plazos, parametros["tau1"], parametros["tau2"]) @ beta


def forward_svensson(parametros: dict[str, float], plazos) -> np.ndarray:
    """Forward instantánea de Svensson."""
    m = np.maximum(np.asarray(plazos, dtype=float), 1e-10)
    x1, x2 = m / parametros["tau1"], m / parametros["tau2"]
    return (parametros["beta0"] + parametros["beta1"] * np.exp(-x1) + parametros["beta2"] * x1 * np.exp(-x1)
            + parametros["beta3"] * x2 * np.exp(-x2))


def ajustar_svensson(plazos, tasas, razon_minima_tau: float = 1.5) -> dict[str, float]:
    """Ajusta Svensson por mínimos cuadrados.

    Para cada par (tau1, tau2) los beta salen de una regresión lineal; los tau se
    buscan primero en una grilla y luego con Nelder-Mead. Se exige tau2 ≥ 1,5·tau1
    para que las dos curvaturas no se confundan.
    """
    m, y = np.asarray(plazos, dtype=float), np.asarray(tasas, dtype=float)

    def ajuste(log_tau):
        tau1, tau2 = np.exp(log_tau)
        x = cargas_svensson(m, tau1, tau2)
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        return beta, float(np.sum((y - x @ beta) ** 2))

    def objetivo(log_tau):
        tau1, tau2 = np.exp(log_tau)
        castigo = 1e3 * max(0.0, razon_minima_tau * tau1 - tau2) ** 2
        return ajuste(log_tau)[1] + castigo

    grilla = [(a, b) for a in np.geomspace(0.1, 10, 25) for b in np.geomspace(0.15, 30, 25)
              if b >= razon_minima_tau * a]
    inicio = min(grilla, key=lambda par: objetivo(np.log(par)))
    final = minimize(objetivo, np.log(inicio), method="Nelder-Mead",
                     options={"xatol": 1e-8, "fatol": 1e-14, "maxiter": 4000})
    beta, sse = ajuste(final.x)
    tau1, tau2 = np.exp(final.x)
    return {"beta0": float(beta[0]), "beta1": float(beta[1]), "beta2": float(beta[2]), "beta3": float(beta[3]),
            "tau1": float(tau1), "tau2": float(tau2), "rmse": float(np.sqrt(sse / len(y)))}


class CurvaParametrica:
    """Curva definida por una función de tasa cero continua, con la interfaz de factores de ``Curva``.

    Sirve para valorizar instrumentos con una curva ajustada, como Nelson-Siegel o
    Svensson, y comparar el resultado con la curva exacta del bootstrapping.
    """

    def __init__(self, funcion_cero, funcion_forward=None):
        self._cero = funcion_cero
        self._forward = funcion_forward

    def cero(self, t):
        resultado = np.asarray(self._cero(np.asarray(t, dtype=float)), dtype=float)
        return float(resultado) if np.ndim(resultado) == 0 else resultado

    def factor(self, t):
        t = np.asarray(t, dtype=float)
        resultado = np.exp(-np.asarray(self.cero(t)) * t)
        return float(resultado) if np.ndim(resultado) == 0 else resultado

    def forward_instantaneo(self, t):
        if self._forward is None:
            raise NotImplementedError("Esta curva no define su forward instantánea.")
        resultado = np.asarray(self._forward(np.asarray(t, dtype=float)), dtype=float)
        return float(resultado) if np.ndim(resultado) == 0 else resultado


class CurvaSvensson(CurvaParametrica):
    """Curva de Svensson con parámetros en decimales (0,05 = 5%) y capitalización continua."""

    def __init__(self, parametros: dict[str, float]):
        self.parametros = parametros
        super().__init__(lambda t: curva_svensson(parametros, np.atleast_1d(t)).reshape(np.shape(t)),
                         lambda t: forward_svensson(parametros, t))
