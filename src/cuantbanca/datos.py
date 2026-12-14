"""Datos públicos de mercado, con caché en CSV dentro de la carpeta datos/.

Reutiliza los clientes del paquete dsaplicado, del repositorio
Data_Science_Aplicado: la API de la Base de Datos Estadísticos del Banco Central
y FRED. La curva Svensson de la Reserva Federal se descarga desde su sitio.

Los notebooks leen siempre la caché, así que corren sin conexión ni claves.
Para actualizar los datos del Banco Central se necesita su token gratuito en la
variable de entorno BCCH_TOKEN o en un archivo .env en la raíz del repositorio.
"""

from __future__ import annotations

import io
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from dsaplicado import bcch
from dsaplicado.datos import cargar_fred, raiz_repositorio

INICIO = date(2008, 1, 1)

# Swap promedio cámara (SPC): tasa fija contra el índice cámara promedio.
SWAP_PESOS = {
    "F022.SPC.TPR.D090.NO.Z.D": "90d", "F022.SPC.TPR.D180.NO.Z.D": "180d", "F022.SPC.TPR.D360.NO.Z.D": "360d",
    "F022.SPC.TIN.AN02.NO.Z.D": "2a", "F022.SPC.TIN.AN03.NO.Z.D": "3a", "F022.SPC.TIN.AN04.NO.Z.D": "4a",
    "F022.SPC.TIN.AN05.NO.Z.D": "5a", "F022.SPC.TIN.AN10.NO.Z.D": "10a",
}
SWAP_UF = {
    "F022.SPC.TIN.AN01.UF.Z.D": "1a", "F022.SPC.TIN.AN02.UF.Z.D": "2a", "F022.SPC.TIN.AN03.UF.Z.D": "3a",
    "F022.SPC.TIN.AN04.UF.Z.D": "4a", "F022.SPC.TIN.AN05.UF.Z.D": "5a", "F022.SPC.TIN.AN10.UF.Z.D": "10a",
    "F022.SPC.TIN.AN20.UF.Z.D": "20a",
}
# Compensación inflacionaria forward que publica el Banco Central a partir de los swaps.
COMPENSACION_SWAP = {
    "F022.SWFW.TAS.E1X1.Z.Z.D": "1en1", "F022.SWFW.TAS.E3X2.Z.Z.D": "3en2", "F022.SWFW.TAS.E5X5.Z.Z.D": "5en5",
}
TASAS_CORTAS = {"F022.TPM.TIN.D001.NO.Z.D": "tpm", "F022.TIB.TIP.D001.NO.Z.D": "tib"}
UF_DIARIA = {"F073.UFF.PRE.Z.D": "uf"}
DOLAR = {"F073.TCO.PRE.Z.D": "dolar"}
# Precio internacional del cobre refinado, en dólares por libra. La serie diaria parte en octubre de 2012;
# la mensual, un promedio del mes, tiene toda la historia.
COBRE = {"F019.PPB.PRE.100.D": "cobre"}
COBRE_MENSUAL = {"F019.PPB.PRE.40.M": "cobre"}
# Tasas de mercado secundario de bonos del Banco Central y la Tesorería, base 365 compuesta anual.
BONOS_PESOS = {"F022.BCLP.TIS.AN02.NO.Z.D": "2a", "F022.BCLP.TIS.AN05.NO.Z.D": "5a", "F022.BCLP.TIS.AN10.NO.Z.D": "10a"}
BONOS_UF = {"F022.BUF.TIS.AN02.UF.Z.D": "2a", "F022.BUF.TIS.AN05.UF.Z.D": "5a", "F022.BUF.TIS.AN10.UF.Z.D": "10a",
            "F022.BUF.TIS.AN20.UF.Z.D": "20a", "F022.BUF.TIS.AN30.UF.Z.D": "30a"}
# IPC mensual y mediana de la Encuesta de Expectativas Económicas (inflación a 12 meses en 11 y 23 meses).
PRECIOS = {"F074.IPC.VAR.Z.Z.C.M": "ipc_mensual", "F089.IPC.V12.14.M": "eee_11m", "F089.IPC.V12.15.M": "eee_23m"}

# Estados financieros mensuales por banco que el Banco Central publica con datos de la CMF.
# Los resultados vienen acumulados en el año; los saldos, a fin de mes. Millones de pesos.
BANCOS = {
    "BBCI": "BCI", "BBIC": "Bice", "BBTG": "BTG Pactual", "BCC": "China Construction Bank", "BCHI": "Bank of China",
    "BCON": "Consorcio", "BDCH": "Banco de Chile", "BEST": "BancoEstado", "BFAL": "Falabella", "BHS": "HSBC",
    "BINT": "Internacional", "BIYC": "Itaú", "BJPM": "JP Morgan", "BRIP": "Ripley", "BSAN": "Santander",
    "BSCO": "Scotiabank", "BSEC": "Security", "BTAN": "Tanner", "BTPO": "Tenpo", "Z": "Sistema",
}
PARTIDAS_BANCOS = {"MIR": "margen_intereses_reajustes", "TAC": "activos", "TPAT": "patrimonio"}

# Rendimientos par del Tesoro de EE.UU. a plazo constante (FRED).
TESORO_EEUU = {
    "DGS1MO": "1m", "DGS3MO": "3m", "DGS6MO": "6m", "DGS1": "1a", "DGS2": "2a", "DGS3": "3a", "DGS5": "5a",
    "DGS7": "7a", "DGS10": "10a", "DGS20": "20a", "DGS30": "30a",
}
URL_SVENSSON_FED = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
CABECERA = {"User-Agent": "Mozilla/5.0 (compatible; cuantbanca/0.1; proyecto educativo)"}


def carpeta_datos() -> Path:
    return raiz_repositorio() / "datos"


def cargar_bde(nombre: str, codigos: dict[str, str], actualizar: bool = False, fin: date | None = None) -> pd.DataFrame:
    """Series diarias del Banco Central desde 2008, guardadas en datos/bcch/<nombre>.csv.

    Al actualizar, la descarga se escribe primero en un archivo aparte y solo
    reemplaza la caché si termina bien.
    """
    ruta = carpeta_datos() / "bcch" / f"{nombre}.csv"
    if ruta.exists() and not actualizar:
        return pd.read_csv(ruta, index_col="fecha", parse_dates=True)
    temporal = ruta.with_name(f"{ruta.stem}_descarga.csv")
    temporal.unlink(missing_ok=True)
    cliente = bcch.ClienteBCCh(bcch.leer_token(raiz_repositorio()))
    tabla = bcch.cargar_series(codigos, INICIO, fin or date.today(), temporal, cliente)
    temporal.replace(ruta)
    return tabla


def cargar_swap_pesos(actualizar: bool = False) -> pd.DataFrame:
    return cargar_bde("swap_camara_pesos", SWAP_PESOS, actualizar)


def cargar_swap_uf(actualizar: bool = False) -> pd.DataFrame:
    return cargar_bde("swap_camara_uf", SWAP_UF, actualizar)


def cargar_compensacion_swap(actualizar: bool = False) -> pd.DataFrame:
    return cargar_bde("compensacion_inflacionaria_swap", COMPENSACION_SWAP, actualizar)


def cargar_tasas_cortas(actualizar: bool = False) -> pd.DataFrame:
    return cargar_bde("tpm_tib", TASAS_CORTAS, actualizar)


def cargar_uf(actualizar: bool = False) -> pd.Series:
    """UF diaria. El Banco Central la publica hasta el día 9 del mes siguiente, así que incluye fechas futuras."""
    return cargar_bde("uf", UF_DIARIA, actualizar, fin=date.today() + timedelta(days=45))["uf"]


def cargar_dolar(actualizar: bool = False) -> pd.Series:
    """Dólar observado, en pesos por dólar."""
    return cargar_bde("dolar", DOLAR, actualizar)["dolar"]


def cargar_cobre(actualizar: bool = False) -> pd.Series:
    """Precio del cobre refinado en dólares por libra, diario."""
    return cargar_bde("cobre", COBRE, actualizar)["cobre"]


def cargar_cobre_mensual(actualizar: bool = False) -> pd.Series:
    """Precio promedio mensual del cobre refinado en dólares por libra, fechado el primer día del mes."""
    return cargar_bde("cobre_mensual", COBRE_MENSUAL, actualizar)["cobre"]


def cargar_bonos_pesos(actualizar: bool = False) -> pd.DataFrame:
    """Tasas de mercado secundario de bonos en pesos (BCP y BTP), en porcentaje."""
    return cargar_bde("bonos_pesos", BONOS_PESOS, actualizar)


def cargar_bonos_uf(actualizar: bool = False) -> pd.DataFrame:
    """Tasas de mercado secundario de bonos en UF (BCU y BTU), en porcentaje."""
    return cargar_bde("bonos_uf", BONOS_UF, actualizar)


def cargar_precios(actualizar: bool = False) -> pd.DataFrame:
    """IPC mensual y expectativas de inflación de la encuesta del Banco Central, en porcentaje."""
    return cargar_bde("precios", PRECIOS, actualizar)


def cargar_bancos(partida: str, actualizar: bool = False) -> pd.DataFrame:
    """Una partida de los estados financieros por banco: margen_intereses_reajustes, activos o patrimonio.

    Devuelve una columna por banco, más el total del sistema, en millones de pesos.
    """
    codigos_partida = {nombre: codigo for codigo, nombre in PARTIDAS_BANCOS.items()}
    if partida not in codigos_partida:
        raise ValueError(f"Partida desconocida: {partida}. Opciones: {list(codigos_partida)}")
    codigos = {f"F022.{codigos_partida[partida]}.STO.Z.{banco}.CLP.M": nombre for banco, nombre in BANCOS.items()}
    return cargar_bde(f"bancos_{partida}", codigos, actualizar)


def cargar_tesoro_eeuu(actualizar: bool = False) -> pd.DataFrame:
    """Rendimientos par del Tesoro en porcentaje, una columna por plazo."""
    carpeta = carpeta_datos() / "fred"
    tabla = pd.DataFrame({etiqueta: cargar_fred(codigo, carpeta, actualizar) for codigo, etiqueta in TESORO_EEUU.items()})
    tabla.index.name = "fecha"
    return tabla.loc[str(INICIO):]


def cargar_svensson_fed(actualizar: bool = False) -> pd.DataFrame:
    """Parámetros y tasas cero de la curva Svensson de la Reserva Federal desde 2008.

    El archivo original pesa unos 16 MB; se guardan solo los parámetros y las
    tasas cero de 1 a 30 años, en porcentaje y capitalización continua.
    """
    ruta = carpeta_datos() / "fed" / "svensson_fed.csv"
    if ruta.exists() and not actualizar:
        return pd.read_csv(ruta, index_col="fecha", parse_dates=True)
    resp = requests.get(URL_SVENSSON_FED, headers=CABECERA, timeout=180)
    resp.raise_for_status()
    texto = resp.text[resp.text.index("Date,BETA0"):]
    tabla = pd.read_csv(io.StringIO(texto), na_values=["NA", ""], parse_dates=["Date"])
    columnas = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"] + [f"SVENY{n:02d}" for n in range(1, 31)]
    tabla = tabla.rename(columns={"Date": "fecha"}).set_index("fecha")[columnas]
    tabla = tabla.loc[str(INICIO):].dropna(subset=["BETA0"])
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(ruta)
    return tabla
