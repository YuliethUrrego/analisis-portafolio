"""Ingesta del portafolio.

Responsabilidad unica: leer el archivo fuente y devolver un DataFrame con tipos
correctos (fechas parseadas, numericos como numeros). NO aplica reglas de negocio
ni limpieza; eso vive en `clean.py` para que cada capa sea testeable por separado.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Ruta por defecto al archivo provisto en la prueba.
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "portafolio.xlsx"

# Columnas esperadas segun el enunciado.
COLUMNAS_ESPERADAS = [
    "producto_id",
    "producto",
    "categoria",
    "mes",
    "fecha_lanzamiento",
    "ingresos",
    "costos",
    "afiliados",
]

# Origen de los seriales de fecha de Excel (sistema de 1900).
_EXCEL_EPOCH = pd.Timestamp("1899-12-30")


def _a_fecha(serie: pd.Series) -> pd.Series:
    """Convierte una columna de fecha a datetime.

    El archivo puede traer las fechas como datetime (si Excel las guardo con
    formato de fecha) o como serial numerico. Se cubren ambos casos para que la
    ingesta sea robusta ante como venga exportado el archivo.
    """
    if pd.api.types.is_numeric_dtype(serie):
        return _EXCEL_EPOCH + pd.to_timedelta(serie.astype("float"), unit="D")
    return pd.to_datetime(serie, errors="coerce")


def load_raw(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Carga el portafolio crudo con fechas parseadas y numericos tipados.

    Devuelve las columnas en el orden esperado. Las columnas numericas se
    fuerzan a numero (los vacios quedan como NaN), pero aqui NO se decide que
    hacer con nulos u outliers: esa es responsabilidad de `clean.py`.
    """
    path = Path(path)
    df = pd.read_excel(path, engine="openpyxl")

    faltantes = set(COLUMNAS_ESPERADAS) - set(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas esperadas en el archivo: {sorted(faltantes)}")

    df = df[COLUMNAS_ESPERADAS].copy()

    df["mes"] = _a_fecha(df["mes"])
    df["fecha_lanzamiento"] = _a_fecha(df["fecha_lanzamiento"])

    for col in ["ingresos", "costos", "afiliados"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["producto_id", "producto", "categoria"]:
        df[col] = df[col].astype("string").str.strip()

    return df


if __name__ == "__main__":
    datos = load_raw()
    print(f"Filas: {len(datos)} | Productos: {datos['producto_id'].nunique()}")
    print(datos.dtypes)
    print(datos.head())
