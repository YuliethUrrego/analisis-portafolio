"""Indicadores financieros del portafolio.

Este modulo es el nucleo reutilizable: lo usan tanto el notebook como el agente
(Seccion C). Todo el calculo numerico vive aqui; el LLM del agente NO calcula,
solo narra lo que este modulo produce.

Indicadores:
  * margen_pct  = (ingresos - costos) / ingresos * 100   [indicador "norte"]
  * costo_por_afiliado = costos / afiliados
  * tendencia   = pendiente de ingresos (regresion lineal) y su version relativa
                  (%/mes) para comparar productos de distinto tamano.

Regla transversal: los calculos excluyen filas con nulos y las marcadas como
outlier (costo negativo, ingreso atipico) para no contaminar promedios ni
pendientes. La exclusion es explicita, no silenciosa.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Etiquetas de los 4 cuadrantes (margen vs tendencia).
# Son NIVELES DE ATENCION, no acciones: el alcance del proyecto es diagnostico
# (describir que sucede), no prescriptivo (la decision es del negocio). Por eso se
# evita "invertir/desinvertir" y se usa un lenguaje de prioridad de seguimiento.
# "alto/bajo" y "rapido/lento" son RELATIVOS a la mediana del portafolio, no a 0:
# como todos los productos crecen, un umbral fijo en 0 no discriminaria la tendencia.
NIVEL_PRIORIDAD = "Prioridad alta (margen alto, crece rápido)"
NIVEL_SOSTENER = "Sostener (margen alto, crece lento)"
NIVEL_OBSERVAR = "Observar (margen bajo, crece rápido)"
NIVEL_REVISAR = "Revisar (margen bajo, crece lento)"


def agregar_indicadores_fila(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas por fila: margen_pct, costo_por_afiliado y validez.

    `valida_margen` marca las filas usables para agregacion financiera:
    ingresos y costos presentes, ingresos > 0 y sin banderas de outlier.
    """
    df = df.copy()
    df["margen_pct"] = (df["ingresos"] - df["costos"]) / df["ingresos"] * 100
    df["costo_por_afiliado"] = df["costos"] / df["afiliados"]

    df["valida_margen"] = (
        df["ingresos"].notna()
        & df["costos"].notna()
        & (df["ingresos"] > 0)
        & ~df["es_outlier_costo"]
        & ~df["es_outlier_ingreso"]
    )
    return df


def _pendiente(y: pd.Series) -> float:
    """Pendiente de una regresion lineal simple y ~ t (indice mensual).

    Devuelve NaN si hay menos de 2 puntos validos. Se usa numpy.polyfit por ser
    lo mas simple y explicable para series mensuales cortas.
    """
    y = y.dropna()
    if len(y) < 2:
        return float("nan")
    t = np.arange(len(y), dtype=float)
    pendiente, _ = np.polyfit(t, y.to_numpy(dtype=float), 1)
    return float(pendiente)


def resumen_por_producto(df: pd.DataFrame) -> pd.DataFrame:
    """Un renglon por producto con sus indicadores agregados del periodo."""
    df = agregar_indicadores_fila(df)
    filas = []
    for pid, sub in df.sort_values("mes").groupby("producto_id"):
        val = sub[sub["valida_margen"]]
        ingresos_val = val["ingresos"]
        pendiente = _pendiente(ingresos_val)
        ingresos_prom = float(ingresos_val.mean()) if len(ingresos_val) else float("nan")
        filas.append(
            {
                "producto_id": pid,
                "producto": sub["producto"].iloc[0],
                "categoria": sub["categoria"].iloc[0],
                "margen_pct": float(val["margen_pct"].mean()) if len(val) else float("nan"),
                "costo_por_afiliado": float(val["costo_por_afiliado"].mean())
                if len(val)
                else float("nan"),
                "pendiente_ingresos": pendiente,
                "tendencia_rel_pct": (pendiente / ingresos_prom * 100)
                if ingresos_prom
                else float("nan"),
                "ingresos_prom": ingresos_prom,
                "afiliados_prom": float(val["afiliados"].mean()) if len(val) else float("nan"),
                "meses_validos": int(len(val)),
            }
        )
    return pd.DataFrame(filas)


def resumen_por_categoria(df: pd.DataFrame) -> pd.DataFrame:
    """Indicadores agregados por categoria (ponderando por filas validas)."""
    df = agregar_indicadores_fila(df)
    val = df[df["valida_margen"]]
    agg = (
        val.groupby("categoria")
        .agg(
            margen_pct=("margen_pct", "mean"),
            costo_por_afiliado=("costo_por_afiliado", "mean"),
            ingresos_prom=("ingresos", "mean"),
            afiliados_prom=("afiliados", "mean"),
            filas_validas=("ingresos", "size"),
        )
        .reset_index()
        .sort_values("margen_pct", ascending=False)
    )
    return agg


def clasificar_cuadrantes(
    resumen: pd.DataFrame,
    umbral_margen: float | None = None,
    umbral_tendencia: float | None = None,
) -> pd.DataFrame:
    """Clasifica cada producto en uno de 4 cuadrantes (margen vs tendencia).

    Ambos umbrales se calibran por defecto a la MEDIANA del portafolio, no a un
    valor fijo. Motivo: en estos datos todos los productos crecen (tendencia > 0),
    asi que un umbral de 0 dejaria el eje de tendencia sin poder discriminante
    (todo cae "creciendo"). Con la mediana, la clasificacion pasa a leerse como
    "por encima / por debajo del portafolio" en cada eje, que es lo accionable.

    - umbral_margen: por defecto la mediana de margen entre productos.
    - umbral_tendencia: por defecto la mediana de la tendencia relativa; puede
      forzarse a 0 (crece/decrece en absoluto) o a cualquier otro valor.
    """
    resumen = resumen.copy()
    if umbral_margen is None:
        umbral_margen = float(resumen["margen_pct"].median())
    if umbral_tendencia is None:
        umbral_tendencia = float(resumen["tendencia_rel_pct"].median())

    def _clasifica(fila) -> str:
        alto = fila["margen_pct"] >= umbral_margen
        crece = fila["tendencia_rel_pct"] >= umbral_tendencia
        if alto and crece:
            return NIVEL_PRIORIDAD
        if alto and not crece:
            return NIVEL_SOSTENER
        if not alto and crece:
            return NIVEL_OBSERVAR
        return NIVEL_REVISAR

    resumen["cuadrante"] = resumen.apply(_clasifica, axis=1)
    resumen.attrs["umbral_margen"] = umbral_margen
    resumen.attrs["umbral_tendencia"] = umbral_tendencia
    return resumen


if __name__ == "__main__":
    from src.clean import clean
    from src.ingest import load_raw

    limpio, _ = clean(load_raw())
    prod = clasificar_cuadrantes(resumen_por_producto(limpio))
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    print("== Por producto ==")
    print(
        prod[
            ["producto", "categoria", "margen_pct", "tendencia_rel_pct", "cuadrante"]
        ].to_string(index=False)
    )
    print(f"\nUmbral margen (mediana): {prod.attrs['umbral_margen']:.1f}%")
    print(f"Umbral tendencia (mediana): {prod.attrs['umbral_tendencia']:.2f} %/mes")
    print("\n== Por categoria ==")
    print(resumen_por_categoria(limpio).to_string(index=False))
