"""Limpieza documentada del portafolio.

Cada regla de limpieza es una funcion pura y explicita. La decision de diseno
central es *no borrar datos en silencio*: los problemas se corrigen cuando hay
una interpretacion defendible (fechas, categorias) o se **marcan con una bandera**
cuando la decision correcta depende del negocio (outliers). Asi el analisis es
reproducible y cada decision queda trazada en un registro (`log`).

Hallazgos que se atienden (confirmados sobre los datos):
  * Mojibake de codificacion: 'á' llega como bytes 0xC3 0xA1 ('Ã¡'). Se repara
    con el roundtrip latin-1 -> utf-8 (ej. 'BÃ¡sico' -> 'Básico').
  * Categorias mal escritas: 'movilidad' -> 'Movilidad', 'Salud Aniaml' -> 'Salud Animal'.
  * Fechas inconsistentes en P08: dia y mes intercambiados (dia 1..12 dentro de
    enero). Al invertir dia/mes se reconstruye la malla mensual esperada.
  * Costo negativo en P03 (2025-01): imposible operativamente -> se marca outlier.
  * Ingreso atipico ($980M en Vida Individual): se marca outlier, no se borra.
  * Mes faltante en P05 (2025-03): se deja el hueco; el forecast usa lo disponible.
  * Nulos (~1% por columna): no se imputan cifras financieras; se excluyen por
    metrica aguas abajo (ver metrics.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# Mapeo explicito de categorias mal escritas a su forma canonica.
MAPEO_CATEGORIAS = {
    "movilidad": "Movilidad",
    "Salud Aniaml": "Salud Animal",
}


@dataclass
class RegistroLimpieza:
    """Traza legible de las decisiones tomadas durante la limpieza."""

    eventos: list[str] = field(default_factory=list)

    def anota(self, mensaje: str) -> None:
        self.eventos.append(mensaje)

    def __str__(self) -> str:  # pragma: no cover - solo presentacion
        return "\n".join(f"- {e}" for e in self.eventos)


def _reparar_texto(valor):
    """Repara mojibake UTF-8 leido como Latin-1 (roundtrip seguro).

    Si el texto ya es correcto o es ASCII puro, el roundtrip falla o no cambia
    nada y se devuelve tal cual; por eso es seguro aplicarlo a todo.
    """
    if not isinstance(valor, str):
        return valor
    try:
        reparado = valor.encode("latin-1").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return valor
    return reparado


def reparar_mojibake(df: pd.DataFrame, log: RegistroLimpieza) -> pd.DataFrame:
    """Corrige el mojibake de codificacion en columnas de texto."""
    df = df.copy()
    cambios = 0
    for col in ["producto", "categoria", "producto_id"]:
        original = df[col].astype("string")
        reparado = original.map(_reparar_texto).astype("string")
        cambios += int((original != reparado).sum())
        df[col] = reparado
    if cambios:
        ejemplo = "'Salud Animal BÃ¡sico' -> 'Salud Animal Básico'"
        log.anota(
            f"Mojibake de codificacion reparado en {cambios} celdas de texto "
            f"(roundtrip latin-1->utf-8). Ej: {ejemplo}."
        )
    return df


def normalizar_categorias(df: pd.DataFrame, log: RegistroLimpieza) -> pd.DataFrame:
    """Unifica categorias mal escritas usando un mapeo explicito (no fuzzy)."""
    df = df.copy()
    antes = df["categoria"].value_counts().to_dict()
    df["categoria"] = df["categoria"].replace(MAPEO_CATEGORIAS)
    for malo, bueno in MAPEO_CATEGORIAS.items():
        n = antes.get(malo, 0)
        if n:
            log.anota(f"Categoria '{malo}' -> '{bueno}' ({n} filas).")
    return df


def corregir_fechas(df: pd.DataFrame, log: RegistroLimpieza) -> pd.DataFrame:
    """Corrige fechas inconsistentes.

    La malla canonica del portafolio es mensual con dia = 1. Cualquier fila con
    `mes.day != 1` proviene de un formato invertido (dia/mes). Como el 'dia'
    observado esta en 1..12, se reinterpreta como el mes real (swap dia<->mes).
    Esto reconstruye la serie mensual de P08 sin inventar datos.
    """
    df = df.copy()
    mal = df["mes"].dt.day != 1
    n = int(mal.sum())
    if n:
        productos = sorted(df.loc[mal, "producto_id"].unique().tolist())
        corregidas = df.loc[mal, "mes"].apply(
            lambda d: pd.Timestamp(year=d.year, month=d.day, day=1)
        )
        df.loc[mal, "mes"] = corregidas
        log.anota(
            f"Fechas con dia<>mes invertidos corregidas ({n} filas, productos {productos}); "
            "se reconstruyo la malla mensual (dia=1)."
        )
    return df


def _fence_iqr(serie: pd.Series, k: float = 3.0) -> tuple[float, float]:
    """Cerco de Tukey (IQR) para outliers, con k conservador (3.0)."""
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def marcar_outliers(df: pd.DataFrame, log: RegistroLimpieza) -> pd.DataFrame:
    """Marca outliers de ingresos y costos SIN borrarlos.

    - Costos negativos: siempre outlier (un costo mensual negativo no es plausible;
      probable error de registro o reversion contable -> validar con finanzas).
    - Ademas, valores fuera del cerco IQR (k=3) *dentro de cada producto*, para
      respetar la escala propia de cada serie.
    Las metricas aguas abajo excluyen las filas marcadas y lo dejan explicito.
    """
    df = df.copy()
    df["es_outlier_costo"] = False
    df["es_outlier_ingreso"] = False

    df.loc[df["costos"] < 0, "es_outlier_costo"] = True

    for _, idx in df.groupby("producto_id").groups.items():
        sub = df.loc[idx]
        for col, flag in [("ingresos", "es_outlier_ingreso"), ("costos", "es_outlier_costo")]:
            valida = sub[col].dropna()
            if col == "costos":
                valida = valida[valida >= 0]  # el negativo ya se marco aparte
            if len(valida) < 4:
                continue
            low, high = _fence_iqr(valida)
            fuera = sub.index[(sub[col] < low) | (sub[col] > high)]
            df.loc[fuera, flag] = True

    n_cost = int(df["es_outlier_costo"].sum())
    n_ing = int(df["es_outlier_ingreso"].sum())
    if n_cost:
        det = df.loc[df["es_outlier_costo"], ["producto", "mes", "costos"]]
        log.anota(f"Outliers de costo marcados: {n_cost}. Ej: " + _muestra(det, "costos"))
    if n_ing:
        det = df.loc[df["es_outlier_ingreso"], ["producto", "mes", "ingresos"]]
        log.anota(f"Outliers de ingreso marcados: {n_ing}. Ej: " + _muestra(det, "ingresos"))
    return df


def _muestra(det: pd.DataFrame, col: str) -> str:
    fila = det.iloc[0]
    return f"{fila['producto']} {fila['mes'].date()} = {fila[col]:,.0f}"


def reportar_nulos(df: pd.DataFrame, log: RegistroLimpieza) -> None:
    """Documenta nulos sin imputarlos (se excluyen por metrica aguas abajo)."""
    nulos = {c: int(df[c].isna().sum()) for c in ["ingresos", "costos", "afiliados"]}
    nulos = {c: n for c, n in nulos.items() if n}
    if nulos:
        log.anota(
            f"Nulos detectados {nulos} (~1% de filas). No se imputan cifras "
            "financieras; se excluyen por metrica para no inventar valores."
        )


def reportar_cobertura(df: pd.DataFrame, log: RegistroLimpieza) -> None:
    """Documenta meses faltantes por producto (p.ej. P05)."""
    conteo = df.groupby("producto_id")["mes"].nunique()
    esperado = int(conteo.max())
    incompletos = conteo[conteo < esperado]
    for pid, n in incompletos.items():
        prod = df.loc[df["producto_id"] == pid, "producto"].iloc[0]
        presentes = set(df.loc[df["producto_id"] == pid, "mes"])
        rango = pd.date_range(df["mes"].min(), df["mes"].max(), freq="MS")
        faltan = sorted(str(m.date()) for m in rango if m not in presentes)
        log.anota(
            f"{prod} ({pid}) tiene {n}/{esperado} meses; faltan {faltan}. "
            "Se deja el hueco; el forecast usa los puntos disponibles."
        )


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, RegistroLimpieza]:
    """Orquesta la limpieza y devuelve (df_limpio, registro de decisiones)."""
    log = RegistroLimpieza()
    df = reparar_mojibake(df, log)
    df = normalizar_categorias(df, log)
    df = corregir_fechas(df, log)
    df = marcar_outliers(df, log)
    reportar_nulos(df, log)
    reportar_cobertura(df, log)
    df = df.sort_values(["producto_id", "mes"]).reset_index(drop=True)
    return df, log


if __name__ == "__main__":
    from src.ingest import load_raw

    limpio, registro = clean(load_raw())
    print("Decisiones de limpieza:")
    print(registro)
    print("\nCategorias finales:", sorted(limpio["categoria"].unique().tolist()))
    print("Outliers costo:", int(limpio["es_outlier_costo"].sum()))
    print("Outliers ingreso:", int(limpio["es_outlier_ingreso"].sum()))
