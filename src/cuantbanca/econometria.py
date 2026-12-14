"""Econometría de series de tiempo para mercados: VAR estructural, cointegración y correlación dinámica.

La estimación base usa statsmodels y arch. Aquí está lo que esas librerías no traen:

- **VAR estructural.** Impulso-respuesta con cualquier matriz de impacto, identificación por
  restricciones de signo dentro de un bloque (Rubio-Ramírez, Waggoner y Zha, 2010), bandas por
  bootstrap de residuos y descomposición histórica de cada variable en sus shocks.
- **Cointegración de Johansen** con la constante restringida al espacio de cointegración, que es
  el caso natural para tasas de interés: sin tendencia, pero con spreads de media distinta de cero.
  Valores críticos por simulación y prueba de razón de verosimilitud de restricciones sobre beta
  (Johansen y Juselius, 1990).
- **Correlación condicional dinámica DCC(1,1)** en dos etapas (Engle, 2002), correlación EWMA de
  RiskMetrics y VaR paramétrico de una cartera con volatilidades y correlaciones que cambian cada día.

Convenciones: las respuestas al impulso se guardan como arreglos [horizonte, variable, shock] y las
correlaciones como [día, factor, factor]. Las correlaciones del día t usan información hasta t-1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

# --- VAR estructural -------------------------------------------------------------------------


def impacto_cholesky(resultado) -> np.ndarray:
    """Matriz de impacto recursiva: el factor de Cholesky de la covarianza de los residuos."""
    return np.linalg.cholesky(np.asarray(resultado.sigma_u, dtype=float))


def impulso_respuesta(resultado, impacto: np.ndarray, horizonte: int) -> np.ndarray:
    """Respuesta de cada variable a cada shock estructural de una desviación estándar.

    Si u_t = B e_t, con B la matriz de impacto, la respuesta en el horizonte h es
    Phi_h B, donde Phi_h son los coeficientes de la forma de medias móviles del VAR.
    Devuelve un arreglo [h, variable, shock] con h = 0, ..., horizonte.
    """
    return np.asarray(resultado.ma_rep(horizonte)) @ np.asarray(impacto, dtype=float)


def descomposicion_varianza(respuestas: np.ndarray) -> np.ndarray:
    """Fracción del error de pronóstico de cada variable que explica cada shock, por horizonte.

    Con shocks ortogonales de varianza uno, el error a h pasos de la variable i es
    la suma de los cuadrados de sus respuestas hasta h - 1. Devuelve [h, variable, shock],
    donde h = 0 es el error a un paso.
    """
    acumulado = np.cumsum(np.asarray(respuestas) ** 2, axis=0)
    return acumulado / acumulado.sum(axis=2, keepdims=True)


def shocks_estructurales(resultado, impacto: np.ndarray, nombres: Sequence[str] | None = None) -> pd.DataFrame:
    """Shocks estructurales e_t = B^-1 u_t, de varianza uno y sin correlación entre sí."""
    residuos = resultado.resid
    e = np.linalg.solve(np.asarray(impacto, dtype=float), np.asarray(residuos, dtype=float).T).T
    indice = residuos.index if isinstance(residuos, pd.DataFrame) else None
    return pd.DataFrame(e, index=indice, columns=list(nombres) if nombres is not None else None)


def descomposicion_historica(resultado, impacto: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Descompone cada variable en una trayectoria base y la contribución de cada shock.

    y_t = base_t + sum_j contribucion_{t, i, j}, donde la contribución del shock j a la
    variable i acumula sus efectos desde el inicio de la muestra, y la base es la
    trayectoria que seguiría el VAR desde sus valores iniciales sin ningún shock.

    Devuelve la base como DataFrame y las contribuciones como arreglo [t, variable, shock].
    """
    e = shocks_estructurales(resultado, impacto).to_numpy()
    n = len(e)
    theta = impulso_respuesta(resultado, impacto, n - 1)
    contribuciones = np.empty((n, e.shape[1], e.shape[1]))
    for t in range(n):
        # Efecto en t del shock de cada período s <= t: theta[t - s] por e[s].
        contribuciones[t] = np.einsum("hij,hj->ij", theta[: t + 1], e[t::-1])
    observado = np.asarray(resultado.model.endog, dtype=float)[resultado.k_ar:]
    base = observado - contribuciones.sum(axis=2)
    indice = resultado.resid.index if isinstance(resultado.resid, pd.DataFrame) else None
    return pd.DataFrame(base, index=indice, columns=resultado.names), contribuciones


def parte_deterministica(resultado) -> np.ndarray:
    """Constante y tendencia de cada observación: el ajuste menos la parte que viene de los rezagos."""
    y = np.asarray(resultado.model.endog, dtype=float)
    p, coefs = resultado.k_ar, resultado.coefs
    ajustado = np.asarray(resultado.fittedvalues, dtype=float)
    rezagos = np.zeros_like(ajustado)
    for i in range(p):
        rezagos += y[p - 1 - i: len(y) - 1 - i] @ coefs[i].T
    return ajustado - rezagos


def bootstrap_respuestas(datos: pd.DataFrame, rezagos: int, tendencia: str,
                         identificar: Callable[[object], np.ndarray], horizonte: int,
                         repeticiones: int = 500, semilla: int = 0) -> np.ndarray:
    """Respuestas al impulso de muestras bootstrap de residuos, con el mismo esquema de identificación.

    Cada muestra se construye recursivamente desde los valores iniciales reales, con los
    coeficientes estimados y residuos remuestreados con reposición. Luego se reestima el
    VAR, se identifica y se calculan las respuestas. Devuelve [repetición, h, variable, shock].
    """
    from statsmodels.tsa.api import VAR

    base = VAR(datos).fit(rezagos, trend=tendencia)
    u = np.asarray(base.resid, dtype=float)
    u = u - u.mean(axis=0)
    deterministica = parte_deterministica(base)
    coefs = base.coefs
    inicial = np.asarray(datos, dtype=float)[:rezagos]
    n, k = u.shape
    generador = np.random.default_rng(semilla)
    resultado = np.empty((repeticiones, horizonte + 1, k, k))
    for b in range(repeticiones):
        choques = u[generador.integers(0, n, n)]
        y = np.empty((n + rezagos, k))
        y[:rezagos] = inicial
        for t in range(n):
            valor = deterministica[t] + choques[t]
            for i in range(rezagos):
                valor = valor + coefs[i] @ y[rezagos + t - 1 - i]
            y[rezagos + t] = valor
        muestra = VAR(pd.DataFrame(y, index=datos.index, columns=datos.columns)).fit(rezagos, trend=tendencia)
        resultado[b] = impulso_respuesta(muestra, identificar(muestra), horizonte)
    return resultado


def _rotacion_aleatoria(dimension: int, generador: np.random.Generator) -> np.ndarray:
    """Matriz ortogonal uniforme (medida de Haar), por la descomposición QR de una normal."""
    q, r = np.linalg.qr(generador.standard_normal((dimension, dimension)))
    return q * np.sign(np.diag(r))


def restricciones_signo(resultado, signos: dict[int, int], horizonte_restriccion: int = 0,
                        bloque: Sequence[int] | None = None, aceptadas: int = 1000,
                        max_intentos: int = 200_000, semilla: int = 0) -> np.ndarray:
    """Vectores de impacto de un shock identificado por el signo de sus respuestas.

    Algoritmo de Rubio-Ramírez, Waggoner y Zha (2010): se rota el factor de Cholesky con
    matrices ortogonales aleatorias y se guardan las columnas cuyas respuestas cumplen los
    signos pedidos, ``{índice de variable: +1 o -1}``, en los horizontes 0 a ``horizonte_restriccion``.

    Con ``bloque`` solo se rotan esas columnas del factor de Cholesky. Si el bloque son las
    últimas variables, sus shocks no mueven en el impacto a las variables anteriores: así se
    combinan restricciones de cero, como la exogeneidad de un bloque externo, con restricciones
    de signo dentro del bloque local.

    Devuelve un arreglo [aceptada, variable] con el impacto de un shock de una desviación estándar.
    """
    p = impacto_cholesky(resultado)
    k = p.shape[0]
    bloque = list(range(k)) if bloque is None else list(bloque)
    phi = np.asarray(resultado.ma_rep(horizonte_restriccion))
    variables = np.array(list(signos))
    esperado = np.array([signos[v] for v in variables])
    generador = np.random.default_rng(semilla)
    guardadas = []
    for _ in range(max_intentos):
        candidatas = p[:, bloque] @ _rotacion_aleatoria(len(bloque), generador)
        for columna in candidatas.T:
            respuestas = phi[:, variables, :] @ columna  # [h, variable restringida]
            for signo in (1.0, -1.0):
                if np.all(np.sign(signo * respuestas) == esperado):
                    guardadas.append(signo * columna)
                    break
            else:
                continue
            break
        if len(guardadas) >= aceptadas:
            break
    if not guardadas:
        raise ValueError("Ninguna rotación cumple los signos pedidos; revisa las restricciones.")
    return np.array(guardadas)


# --- Cointegración de Johansen -------------------------------------------------------------------


@dataclass
class Johansen:
    """Resultado del procedimiento de Johansen con constante restringida.

    ``vectores`` tiene una fila por variable más una fila final para la constante:
    cada columna es una relación de cointegración candidata, de la más a la menos estacionaria.
    """

    nombres: list[str]
    autovalores: np.ndarray
    vectores: np.ndarray
    traza: np.ndarray
    maximo: np.ndarray
    n_obs: int
    s00: np.ndarray
    s01: np.ndarray
    s11: np.ndarray

    def beta(self, rango: int) -> pd.DataFrame:
        """Relaciones de cointegración normalizadas: identidad en las primeras ``rango`` variables."""
        b = self.vectores[:, :rango]
        b = b @ np.linalg.inv(b[:rango, :rango])
        return pd.DataFrame(b, index=self.nombres + ["constante"], columns=[f"relación {i + 1}" for i in range(rango)])

    def alfa(self, rango: int) -> pd.DataFrame:
        """Velocidades de ajuste: cuánto corrige cada variable un desequilibrio de cada relación."""
        b = self.beta(rango).to_numpy()
        a = self.s01 @ b @ np.linalg.inv(b.T @ self.s11 @ b)
        return pd.DataFrame(a, index=self.nombres, columns=[f"relación {i + 1}" for i in range(rango)])


def johansen(datos: pd.DataFrame, k_ar_diff: int) -> Johansen:
    """Procedimiento de Johansen con la constante restringida al espacio de cointegración.

    Modelo: dy_t = alfa (beta' y_{t-1} + c) + sum_i Gamma_i dy_{t-i} + e_t. Se concentran los
    rezagos de las diferencias regresando dy_t y (y_{t-1}, 1) en ellos, y se resuelve el
    problema de autovalores |lambda S11 - S10 S00^-1 S01| = 0 con los momentos de esos residuos.
    """
    y = np.asarray(datos, dtype=float)
    dy = np.diff(y, axis=0)
    n = len(dy) - k_ar_diff
    z0 = dy[k_ar_diff:]
    z1 = np.column_stack([y[k_ar_diff:-1], np.ones(n)])
    if k_ar_diff:
        z2 = np.column_stack([dy[k_ar_diff - i: len(dy) - i] for i in range(1, k_ar_diff + 1)])
        r0 = z0 - z2 @ np.linalg.lstsq(z2, z0, rcond=None)[0]
        r1 = z1 - z2 @ np.linalg.lstsq(z2, z1, rcond=None)[0]
    else:
        r0, r1 = z0, z1
    s00, s01, s11 = r0.T @ r0 / n, r0.T @ r1 / n, r1.T @ r1 / n
    valores, vectores = linalg.eigh(s01.T @ np.linalg.solve(s00, s01), s11)
    orden = np.argsort(valores)[::-1]
    k = y.shape[1]
    valores, vectores = valores[orden][:k], vectores[:, orden][:, :k]
    valores = np.clip(valores, 0.0, 1.0 - 1e-12)
    logs = np.log(1 - valores)
    traza = np.array([-n * logs[r:].sum() for r in range(k)])
    maximo = -n * logs
    return Johansen(list(datos.columns), valores, vectores, traza, maximo, n, s00, s01, s11)


def valores_criticos_traza(dimensiones: Sequence[int], niveles: Sequence[float] = (0.90, 0.95, 0.99),
                           n_obs: int = 500, repeticiones: int = 4000, semilla: int = 0) -> tuple[pd.DataFrame, dict]:
    """Valores críticos de la prueba de la traza por simulación, con constante restringida.

    Bajo la hipótesis nula de rango r en un sistema de k variables quedan k - r tendencias
    comunes, y el estadístico se distribuye como el de k - r caminatas aleatorias
    independientes. Devuelve la tabla de cuantiles por k - r y las simulaciones, para p-valores.
    """
    generador = np.random.default_rng(semilla)
    simulaciones = {}
    for d in dimensiones:
        estadisticos = np.empty(repeticiones)
        for i in range(repeticiones):
            caminata = np.cumsum(generador.standard_normal((n_obs, d)), axis=0)
            estadisticos[i] = johansen(pd.DataFrame(caminata), 0).traza[0]
        simulaciones[d] = estadisticos
    tabla = pd.DataFrame({f"{100 * nivel:g}%": [np.quantile(simulaciones[d], nivel) for d in dimensiones]
                          for nivel in niveles}, index=pd.Index(list(dimensiones), name="k - r"))
    return tabla, simulaciones


def prueba_rango(resultado: Johansen, simulaciones: dict) -> pd.DataFrame:
    """Prueba de la traza secuencial: se elige el primer rango que no se rechaza al 5%."""
    k = len(resultado.nombres)
    filas = []
    for r in range(k):
        simulado = simulaciones[k - r]
        filas.append({"hipótesis nula": f"rango ≤ {r}", "autovalor": resultado.autovalores[r],
                      "traza": resultado.traza[r], "crítico 95%": np.quantile(simulado, 0.95),
                      "p-valor": float((simulado >= resultado.traza[r]).mean())})
    return pd.DataFrame(filas).set_index("hipótesis nula")


def prueba_restriccion_beta(resultado: Johansen, h: np.ndarray, rango: int) -> dict:
    """Prueba de razón de verosimilitud de beta = H phi (Johansen y Juselius, 1990).

    ``h`` tiene una fila por variable más una para la constante, y sus columnas generan el
    espacio donde debe estar beta. El estadístico es n sum_i log((1 - lambda*_i) / (1 - lambda_i))
    sobre las ``rango`` relaciones, con rango por (filas - columnas de H) grados de libertad.
    """
    h = np.asarray(h, dtype=float)
    a = h.T @ resultado.s01.T @ np.linalg.solve(resultado.s00, resultado.s01) @ h
    valores, vectores = linalg.eigh(a, h.T @ resultado.s11 @ h)
    orden = np.argsort(valores)[::-1]
    restringidos = np.clip(valores[orden][:rango], 0.0, 1.0 - 1e-12)
    libres = resultado.autovalores[:rango]
    lr = float(resultado.n_obs * np.sum(np.log((1 - restringidos) / (1 - libres))))
    gl = rango * (h.shape[0] - h.shape[1])
    beta = h @ vectores[:, orden][:, :rango]
    return {"estadístico": lr, "grados de libertad": gl, "p-valor": float(stats.chi2.sf(lr, gl)),
            "beta restringido": beta}


def vida_media_desequilibrio(alfa: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Períodos para que se cierre la mitad de un desequilibrio, ignorando la dinámica de corto plazo.

    Las relaciones z_t = beta' y_t evolucionan aproximadamente como z_t = (I + beta' alfa) z_{t-1}.
    ``beta`` es la parte de las variables, sin la fila de la constante.
    """
    raices = np.abs(np.linalg.eigvals(np.eye(alfa.shape[1]) + np.asarray(beta).T @ np.asarray(alfa)))
    return np.sort(np.log(0.5) / np.log(raices))


def tendencias_comunes(alfa: np.ndarray) -> np.ndarray:
    """Pesos de las tendencias comunes: el complemento ortogonal de alfa.

    En un sistema de k variables con r relaciones quedan k - r tendencias comunes, que son
    la suma acumulada de alfa_perp' e_t. Una variable con peso alto empuja la tendencia: sus
    shocks tienen efectos permanentes. Una variable con peso cero solo corrige desequilibrios.
    Cada columna se normaliza para que sus pesos absolutos sumen uno.
    """
    perpendicular = linalg.null_space(np.asarray(alfa, dtype=float).T)
    perpendicular = perpendicular / np.abs(perpendicular).sum(axis=0)
    return perpendicular * np.sign(perpendicular[np.argmax(np.abs(perpendicular), axis=0), range(perpendicular.shape[1])])


# --- Correlación dinámica y VaR de cartera ---------------------------------------------------------


def correlaciones_dcc(z: np.ndarray, a: float, b: float, qbar: np.ndarray | None = None) -> np.ndarray:
    """Correlaciones DCC(1,1) de Engle (2002) a partir de residuos estandarizados.

    Q_t = (1 - a - b) Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1} y R_t = diag(Q_t)^-1/2 Q_t diag(Q_t)^-1/2.
    La correlación del día t usa los residuos hasta t - 1: es un pronóstico a un día.
    """
    z = np.asarray(z, dtype=float)
    qbar = z.T @ z / len(z) if qbar is None else np.asarray(qbar, dtype=float)
    q = qbar.copy()
    constante = (1 - a - b) * qbar
    correlaciones = np.empty((len(z), z.shape[1], z.shape[1]))
    for t in range(len(z)):
        d = 1.0 / np.sqrt(np.diag(q))
        correlaciones[t] = q * np.outer(d, d)
        q = constante + a * np.outer(z[t], z[t]) + b * q
    return correlaciones


def _negativa_verosimilitud_dcc(parametros: np.ndarray, z: np.ndarray, qbar: np.ndarray) -> float:
    a, b = parametros
    if a < 0 or b < 0 or a + b >= 0.9995:
        return 1e12
    r = correlaciones_dcc(z, a, b, qbar)
    _, logdet = np.linalg.slogdet(r)
    cuadratico = np.einsum("ti,tij,tj->t", z, np.linalg.inv(r), z)
    return 0.5 * float(np.sum(logdet + cuadratico - np.sum(z**2, axis=1)))


def ajustar_dcc(z: np.ndarray, inicial: tuple[float, float] = (0.03, 0.94)) -> dict:
    """Estima a y b del DCC(1,1) por máxima verosimilitud de la parte de correlación.

    Es la segunda etapa del método de Engle: los residuos ya vienen estandarizados por
    sus GARCH univariados. Qbar se fija en la matriz de segundos momentos de los residuos.
    """
    z = np.asarray(z, dtype=float)
    qbar = z.T @ z / len(z)
    ajuste = optimize.minimize(_negativa_verosimilitud_dcc, np.array(inicial), args=(z, qbar), method="Nelder-Mead",
                               options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 2000})
    a, b = (float(x) for x in ajuste.x)
    return {"a": a, "b": b, "persistencia": a + b, "log_verosimilitud": -float(ajuste.fun), "qbar": qbar,
            "convergió": bool(ajuste.success)}


def simular_dcc(n: int, a: float, b: float, correlacion: np.ndarray, semilla: int = 0) -> np.ndarray:
    """Simula residuos normales estandarizados con correlación DCC(1,1), para validar la estimación."""
    generador = np.random.default_rng(semilla)
    qbar = np.asarray(correlacion, dtype=float)
    q = qbar.copy()
    z = np.empty((n, qbar.shape[0]))
    for t in range(n):
        d = 1.0 / np.sqrt(np.diag(q))
        r = q * np.outer(d, d)
        z[t] = np.linalg.cholesky(r) @ generador.standard_normal(qbar.shape[0])
        q = (1 - a - b) * qbar + a * np.outer(z[t], z[t]) + b * q
    return z


def covarianza_ewma(x: np.ndarray, lam: float = 0.94, ventana_inicial: int = 60) -> np.ndarray:
    """Covarianza EWMA de RiskMetrics: S_t = lam S_{t-1} + (1 - lam) x_{t-1} x_{t-1}'.

    Parte con la covarianza de las primeras ``ventana_inicial`` observaciones. La covarianza
    del día t usa los datos hasta t - 1.
    """
    x = np.asarray(x, dtype=float)
    s = np.cov(x[:ventana_inicial].T, bias=True)
    covarianzas = np.empty((len(x), x.shape[1], x.shape[1]))
    for t in range(len(x)):
        covarianzas[t] = s
        s = lam * s + (1 - lam) * np.outer(x[t], x[t])
    return covarianzas


def a_correlacion(covarianzas: np.ndarray) -> np.ndarray:
    """Correlaciones a partir de covarianzas [t, i, j]."""
    d = 1.0 / np.sqrt(np.einsum("tii->ti", covarianzas))
    return covarianzas * d[:, :, None] * d[:, None, :]


def volatilidad_cartera(exposiciones: np.ndarray, volatilidades: np.ndarray, correlaciones: np.ndarray) -> np.ndarray:
    """Desviación estándar del resultado de una cartera lineal: raíz de w' D R D w.

    ``exposiciones`` es el resultado por unidad de cada factor [t, factor], ``volatilidades`` la
    desviación de cada factor [t, factor] y ``correlaciones`` [t, factor, factor].
    """
    w = np.asarray(exposiciones, dtype=float) * np.asarray(volatilidades, dtype=float)
    return np.sqrt(np.einsum("ti,tij,tj->t", w, np.asarray(correlaciones, dtype=float), w))


def var_normal_cartera(volatilidad: np.ndarray, nivel: float = 0.99) -> np.ndarray:
    """VaR paramétrico normal, como pérdida positiva, a partir de la desviación del resultado."""
    return stats.norm.ppf(nivel) * np.asarray(volatilidad, dtype=float)


def _continuar_garch(ajuste, retornos: pd.Series) -> pd.Series:
    """Volatilidad condicional de un GARCH o GJR-GARCH ajustado, extendida a toda la serie.

    Dentro de la muestra de estimación usa la del ajuste. Después sigue la recursión
    sigma2_t = omega + (alfa + gamma 1[e_{t-1} < 0]) e_{t-1}^2 + beta sigma2_{t-1} con los
    parámetros fijos, así que el valor del día t solo depende de datos hasta t - 1.
    """
    par = ajuste.params
    omega, alfa, beta = float(par["omega"]), float(par["alpha[1]"]), float(par["beta[1]"])
    gamma = float(par.get("gamma[1]", 0.0))
    dentro = ajuste.conditional_volatility
    residuos = (retornos - float(par["mu"])).to_numpy()
    n_dentro = len(dentro)
    sigma = np.empty(len(retornos))
    sigma[:n_dentro] = dentro.to_numpy()
    varianza = sigma[n_dentro - 1] ** 2
    for t in range(n_dentro, len(retornos)):
        e = residuos[t - 1]
        varianza = omega + (alfa + (gamma if e < 0 else 0.0)) * e**2 + beta * varianza
        sigma[t] = np.sqrt(varianza)
    return pd.Series(sigma, index=retornos.index)


def garch_dcc_fuera_de_muestra(cambios: pd.DataFrame, cortes: Sequence, especificacion: dict | None = None) -> dict:
    """Volatilidades GARCH y correlaciones DCC pronosticadas sin mirar el futuro.

    En cada fecha de ``cortes`` se estiman un GARCH por factor y el DCC con los datos hasta
    ese día. Con esos parámetros fijos se extiende la recursión hasta el corte siguiente, y se
    guardan las volatilidades y correlaciones de ese período. Como la recursión del día t usa
    datos hasta t - 1, cada pronóstico es fuera de muestra.

    Devuelve volatilidades [día, factor], correlaciones DCC y constantes (CCC) [día, factor,
    factor] del período de prueba, y los parámetros estimados en cada corte.
    """
    from arch import arch_model

    especificacion = especificacion or {"mean": "Constant", "vol": "GARCH", "p": 1, "q": 1, "dist": "t"}
    cortes = [pd.Timestamp(c) for c in cortes]
    volatilidades, dcc, ccc, parametros, parametros_dcc = [], [], [], [], []
    inicial = (0.03, 0.94)
    for i, corte in enumerate(cortes):
        siguiente = cortes[i + 1] if i + 1 < len(cortes) else cambios.index[-1]
        prueba = cambios.index[(cambios.index > corte) & (cambios.index <= siguiente)]
        if prueba.empty:
            continue
        hasta = cambios.loc[:siguiente]
        sigma, z = {}, {}
        for factor in cambios.columns:
            ajuste = arch_model(cambios.loc[:corte, factor], **especificacion).fit(disp="off", show_warning=False)
            sigma[factor] = _continuar_garch(ajuste, hasta[factor])
            z[factor] = (hasta[factor] - ajuste.params["mu"]) / sigma[factor]
            parametros.append({"corte": corte, "factor": factor, **ajuste.params.to_dict()})
        z = pd.DataFrame(z)
        ajuste_dcc = ajustar_dcc(z.loc[:corte].to_numpy(), inicial)
        inicial = (ajuste_dcc["a"], ajuste_dcc["b"])
        parametros_dcc.append({"corte": corte, "a": ajuste_dcc["a"], "b": ajuste_dcc["b"]})
        correlaciones = correlaciones_dcc(z.to_numpy(), ajuste_dcc["a"], ajuste_dcc["b"], ajuste_dcc["qbar"])
        posiciones = hasta.index.get_indexer(prueba)
        volatilidades.append(pd.DataFrame(sigma).iloc[posiciones])
        dcc.append(correlaciones[posiciones])
        d = 1 / np.sqrt(np.diag(ajuste_dcc["qbar"]))
        ccc.append(np.repeat((ajuste_dcc["qbar"] * np.outer(d, d))[None], len(prueba), axis=0))
    return {"volatilidades": pd.concat(volatilidades), "dcc": np.concatenate(dcc), "ccc": np.concatenate(ccc),
            "parametros": pd.DataFrame(parametros), "parametros_dcc": pd.DataFrame(parametros_dcc)}
