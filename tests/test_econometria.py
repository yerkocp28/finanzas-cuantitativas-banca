"""Pruebas del módulo de econometría contra statsmodels, contra tablas publicadas y con datos simulados."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import VECM

from cuantbanca import econometria as ec


def var_simulado(n: int = 300, semilla: int = 1) -> pd.DataFrame:
    """VAR(2) estable de tres variables con shocks correlacionados."""
    generador = np.random.default_rng(semilla)
    a1 = np.array([[0.5, 0.1, 0.0], [0.2, 0.4, 0.1], [0.0, 0.3, 0.3]])
    a2 = np.array([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.0, 0.1]])
    covarianza = np.array([[1.0, 0.4, 0.2], [0.4, 1.0, 0.3], [0.2, 0.3, 1.0]])
    choques = generador.multivariate_normal(np.zeros(3), covarianza, n + 50)
    y = np.zeros((n + 50, 3))
    for t in range(2, n + 50):
        y[t] = 0.2 + a1 @ y[t - 1] + a2 @ y[t - 2] + choques[t]
    indice = pd.date_range("2000-01-01", periods=n, freq="MS")
    return pd.DataFrame(y[50:], index=indice, columns=["x", "y", "z"])


def curva_cointegrada(n: int = 400, semilla: int = 2) -> pd.DataFrame:
    """Tres tasas con una tendencia común: los spreads son AR(1) estacionarios con media distinta de cero."""
    generador = np.random.default_rng(semilla)
    tendencia = np.cumsum(generador.standard_normal(n) * 0.2) + 5
    spread_1, spread_2 = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        spread_1[t] = 0.8 * spread_1[t - 1] + generador.standard_normal() * 0.1
        spread_2[t] = 0.7 * spread_2[t - 1] + generador.standard_normal() * 0.1
    corta = tendencia
    media = corta + 0.5 + spread_1
    larga = media + 0.8 + spread_2
    return pd.DataFrame({"corta": corta, "media": media, "larga": larga})


# --- VAR estructural ---------------------------------------------------------------------------


def test_impulso_respuesta_de_cholesky_coincide_con_statsmodels():
    resultado = VAR(var_simulado()).fit(2)
    propio = ec.impulso_respuesta(resultado, ec.impacto_cholesky(resultado), 12)
    assert np.allclose(propio, resultado.irf(12).orth_irfs)


def test_descomposicion_de_varianza_coincide_con_statsmodels():
    resultado = VAR(var_simulado()).fit(2)
    propia = ec.descomposicion_varianza(ec.impulso_respuesta(resultado, ec.impacto_cholesky(resultado), 9))
    referencia = resultado.fevd(10).decomp  # [variable, h, shock]
    assert np.allclose(propia, np.transpose(referencia, (1, 0, 2)))
    assert np.allclose(propia.sum(axis=2), 1.0)


def test_shocks_estructurales_tienen_varianza_uno_y_no_se_correlacionan():
    resultado = VAR(var_simulado()).fit(2)
    e = ec.shocks_estructurales(resultado, ec.impacto_cholesky(resultado)).to_numpy()
    n = len(e)
    gl = n - resultado.k_ar * 3 - 1  # statsmodels divide la covarianza por los grados de libertad
    assert np.allclose(e.T @ e / gl, np.eye(3), atol=1e-10)


def test_descomposicion_historica_suma_los_datos_y_la_base_no_tiene_shocks():
    datos = var_simulado()
    resultado = VAR(datos).fit(2, trend="ct")
    base, contribuciones = ec.descomposicion_historica(resultado, ec.impacto_cholesky(resultado))
    observado = datos.to_numpy()[2:]
    assert np.allclose(base.to_numpy() + contribuciones.sum(axis=2), observado)
    # La base es la recursión del VAR desde los valores iniciales, sin shocks.
    deterministica = ec.parte_deterministica(resultado)
    y = list(datos.to_numpy()[:2])
    for t in range(len(observado)):
        y.append(deterministica[t] + resultado.coefs[0] @ y[-1] + resultado.coefs[1] @ y[-2])
    assert np.allclose(base.to_numpy(), np.array(y[2:]), atol=1e-8)


def test_bootstrap_centrado_en_la_estimacion():
    datos = var_simulado(n=400)
    resultado = VAR(datos).fit(2)
    puntual = ec.impulso_respuesta(resultado, ec.impacto_cholesky(resultado), 6)
    muestras = ec.bootstrap_respuestas(datos, 2, "c", ec.impacto_cholesky, 6, repeticiones=200, semilla=3)
    assert muestras.shape == (200, 7, 3, 3)
    inferior, superior = np.quantile(muestras, [0.025, 0.975], axis=0)
    # La estimación puntual del impacto queda dentro de la banda del 95%.
    assert np.all((puntual[0] >= inferior[0] - 1e-9) & (puntual[0] <= superior[0] + 1e-9))


def test_restricciones_de_signo_respetan_covarianza_signos_y_bloque():
    resultado = VAR(var_simulado()).fit(2)
    sigma = np.asarray(resultado.sigma_u)
    impactos = ec.restricciones_signo(resultado, {1: 1, 2: 1}, horizonte_restriccion=2, bloque=[1, 2],
                                      aceptadas=200, semilla=4)
    phi = resultado.ma_rep(2)
    for b in impactos:
        assert b @ np.linalg.solve(sigma, b) == pytest.approx(1.0)  # shock de varianza uno
        assert b[0] == pytest.approx(0.0, abs=1e-12)  # no mueve a la variable fuera del bloque en el impacto
        respuestas = phi @ b
        assert np.all(respuestas[:, 1] > 0) and np.all(respuestas[:, 2] > 0)


# --- Johansen ---------------------------------------------------------------------------------------


def test_johansen_coincide_con_el_vecm_de_statsmodels():
    datos = curva_cointegrada()
    resultado = ec.johansen(datos, k_ar_diff=1)
    vecm = VECM(datos, k_ar_diff=1, coint_rank=2, deterministic="ci").fit()
    beta = resultado.beta(2)
    assert np.allclose(beta.iloc[:3].to_numpy(), vecm.beta, atol=1e-8)
    assert np.allclose(beta.loc["constante"].to_numpy(), np.ravel(vecm.const_coint), atol=1e-8)
    assert np.allclose(resultado.alfa(2).to_numpy(), vecm.alpha, atol=1e-8)


def test_valores_criticos_simulados_reproducen_la_tabla_publicada():
    # MacKinnon, Haug y Michelis (1999), constante restringida, 95%.
    tabla, _ = ec.valores_criticos_traza([1, 2], niveles=(0.95,), n_obs=400, repeticiones=3000, semilla=5)
    assert tabla.loc[1, "95%"] == pytest.approx(9.16, rel=0.06)
    assert tabla.loc[2, "95%"] == pytest.approx(20.26, rel=0.06)


def test_rango_y_restriccion_de_spreads_en_una_curva_simulada():
    datos = curva_cointegrada()
    resultado = ec.johansen(datos, k_ar_diff=1)
    _, simulaciones = ec.valores_criticos_traza([1, 2, 3], niveles=(0.95,), n_obs=400, repeticiones=1500, semilla=6)
    rango = ec.prueba_rango(resultado, simulaciones)
    assert rango["p-valor"].iloc[0] < 0.05 and rango["p-valor"].iloc[1] < 0.05 and rango["p-valor"].iloc[2] > 0.05
    # Los spreads (1, -1, 0) y (0, 1, -1) con constantes libres son las relaciones verdaderas: no se rechazan.
    spreads = np.array([[1, 0, 0], [-1, 1, 0], [0, -1, 0], [0, 0, 1]])
    assert ec.prueba_restriccion_beta(resultado, spreads, 2)["p-valor"] > 0.05
    # Relaciones sin constante, que obligan a spreads de media cero, se rechazan.
    sin_constante = np.array([[1, 0], [-1, 1], [0, -1], [0, 0]])
    assert ec.prueba_restriccion_beta(resultado, sin_constante, 2)["p-valor"] < 0.01


def test_vida_media_de_un_desequilibrio_ar1():
    # Un spread que cierra 20% de su brecha por período: vida media log(0,5)/log(0,8).
    alfa = np.array([[0.0], [-0.2]])
    beta = np.array([[-1.0], [1.0]])
    assert ec.vida_media_desequilibrio(alfa, beta)[0] == pytest.approx(np.log(0.5) / np.log(0.8))


# --- Correlación dinámica -------------------------------------------------------------------------------


def test_dcc_recupera_sus_parametros():
    correlacion = np.array([[1.0, 0.5, -0.3], [0.5, 1.0, 0.2], [-0.3, 0.2, 1.0]])
    z = ec.simular_dcc(3000, 0.05, 0.90, correlacion, semilla=7)
    ajuste = ec.ajustar_dcc(z)
    assert ajuste["a"] == pytest.approx(0.05, abs=0.02)
    assert ajuste["b"] == pytest.approx(0.90, abs=0.05)


def test_dcc_sin_dinamica_es_la_correlacion_constante():
    generador = np.random.default_rng(8)
    z = generador.standard_normal((500, 3))
    r = ec.correlaciones_dcc(z, 0.0, 0.0)
    qbar = z.T @ z / len(z)
    d = 1 / np.sqrt(np.diag(qbar))
    assert np.allclose(r, qbar * np.outer(d, d))
    assert np.allclose(np.einsum("tii->ti", ec.correlaciones_dcc(z, 0.05, 0.9)), 1.0)


def test_ewma_y_volatilidad_de_cartera():
    generador = np.random.default_rng(9)
    x = generador.standard_normal((300, 2))
    covarianzas = ec.covarianza_ewma(x, lam=0.94)
    # Recursión de RiskMetrics a mano para el último día.
    s = np.cov(x[:60].T, bias=True)
    for t in range(299):
        s = 0.94 * s + 0.06 * np.outer(x[t], x[t])
    assert np.allclose(covarianzas[-1], s)
    # Dos factores con exposición uno y correlación -1 se cancelan.
    vol = ec.volatilidad_cartera(np.ones((1, 2)), np.array([[2.0, 2.0]]), np.array([[[1.0, -1.0], [-1.0, 1.0]]]))
    assert vol[0] == pytest.approx(0.0, abs=1e-9)
    assert ec.var_normal_cartera(np.array([1.0]))[0] == pytest.approx(2.3263, abs=1e-4)


def test_tendencias_comunes_son_ortogonales_a_alfa():
    alfa = np.array([[-0.2, 0.1], [0.1, -0.3], [0.05, 0.02]])
    pesos = ec.tendencias_comunes(alfa)
    assert pesos.shape == (3, 1)
    assert np.allclose(alfa.T @ pesos, 0.0, atol=1e-12)
    assert np.abs(pesos).sum() == pytest.approx(1.0)


def test_garch_dcc_fuera_de_muestra_no_mira_el_futuro():
    generador = np.random.default_rng(10)
    indice = pd.bdate_range("2018-01-01", periods=900)
    cambios = pd.DataFrame(generador.standard_t(6, (900, 2)) * [0.8, 1.5], index=indice, columns=["a", "b"])
    cortes = [indice[599], indice[749]]
    base = ec.garch_dcc_fuera_de_muestra(cambios, cortes)
    assert len(base["volatilidades"]) == 900 - 600 and base["dcc"].shape == (300, 2, 2)
    # Cambiar el último dato no altera el pronóstico de ese mismo día: solo usa datos hasta el día anterior.
    alterado = cambios.copy()
    alterado.iloc[-1] = [25.0, -40.0]
    otro = ec.garch_dcc_fuera_de_muestra(alterado, cortes)
    assert np.allclose(base["volatilidades"].to_numpy(), otro["volatilidades"].to_numpy())
    assert np.allclose(base["dcc"], otro["dcc"])


def test_la_recursion_garch_extiende_el_ajuste_de_arch():
    from arch import arch_model

    generador = np.random.default_rng(11)
    retornos = pd.Series(generador.standard_t(6, 1200), index=pd.bdate_range("2015-01-01", periods=1200))
    for o in (0, 1):
        especificacion = {"mean": "Constant", "vol": "GARCH", "p": 1, "o": o, "q": 1, "dist": "t"}
        ajuste = arch_model(retornos.iloc[:1000], **especificacion).fit(disp="off")
        extendida = ec._continuar_garch(ajuste, retornos)
        # Con los mismos parámetros y la misma partida, arch sobre la serie completa da la misma recursión.
        completa = arch_model(retornos, **especificacion).fix(ajuste.params, last_obs=None).conditional_volatility
        assert np.allclose(extendida.iloc[:1000], ajuste.conditional_volatility)
        assert np.allclose(extendida.iloc[1000:], completa.iloc[1000:], rtol=1e-3)
