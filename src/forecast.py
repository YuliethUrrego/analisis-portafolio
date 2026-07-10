"""Proyeccion simple del indicador "norte" (margen %) a 3 meses.

Decision de modelado: con series mensuales cortas (17-18 puntos) una regresion
lineal simple es *lo mas justificado y explicable*, no lo mas sofisticado (tal
como pide el enunciado). Modelos con estacionalidad o autoregresion no son
defendibles con tan pocos puntos y anadirian complejidad sin evidencia.

Se proyecta sobre la serie mensual de margen ya limpia (excluyendo outliers y
nulos). Se reporta la pendiente y una banda simple (+/- 1 desviacion de los
residuos) como recordatorio honesto de la incertidumbre, sin sobre-prometer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.metrics import agregar_indicadores_fila

HORIZONTE_DEFECTO = 3


@dataclass
class Proyeccion:
    """Resultado de proyectar el margen de un producto (o del portafolio)."""

    etiqueta: str
    historico: pd.Series  # index=fecha, value=margen_pct
    futuro: pd.Series  # index=fecha, value=margen_pct proyectado
    pendiente_mensual: float  # puntos de margen por mes
    banda: float  # +/- puntos (1 desv. de residuos)

    @property
    def valor_final(self) -> float:
        return float(self.futuro.iloc[-1]) if len(self.futuro) else float("nan")


def _serie_margen_producto(df: pd.DataFrame, producto_id: str) -> pd.Series:
    sub = df[(df["producto_id"] == producto_id) & df["valida_margen"]].sort_values("mes")
    return pd.Series(sub["margen_pct"].to_numpy(), index=sub["mes"].to_numpy())


def _serie_margen_portafolio(df: pd.DataFrame) -> pd.Series:
    val = df[df["valida_margen"]]
    serie = val.groupby("mes")["margen_pct"].mean().sort_index()
    return serie


def proyectar_serie(serie: pd.Series, etiqueta: str, horizonte: int = HORIZONTE_DEFECTO) -> Proyeccion:
    """Ajusta margen ~ t (lineal) y proyecta `horizonte` meses hacia adelante."""
    serie = serie.dropna()
    if len(serie) < 3:
        raise ValueError(f"Serie '{etiqueta}' con muy pocos puntos ({len(serie)}) para proyectar.")

    t = np.arange(len(serie), dtype=float)
    y = serie.to_numpy(dtype=float)
    pendiente, intercepto = np.polyfit(t, y, 1)

    ajuste = pendiente * t + intercepto
    residuos = y - ajuste
    banda = float(np.std(residuos, ddof=1)) if len(residuos) > 2 else float("nan")

    ult_fecha = pd.Timestamp(serie.index[-1])
    fechas_fut = pd.date_range(ult_fecha, periods=horizonte + 1, freq="MS")[1:]
    t_fut = np.arange(len(serie), len(serie) + horizonte, dtype=float)
    y_fut = pendiente * t_fut + intercepto

    return Proyeccion(
        etiqueta=etiqueta,
        historico=serie,
        futuro=pd.Series(y_fut, index=fechas_fut),
        pendiente_mensual=float(pendiente),
        banda=banda,
    )


def proyectar_producto(
    df: pd.DataFrame, producto_id: str, horizonte: int = HORIZONTE_DEFECTO
) -> Proyeccion:
    df = agregar_indicadores_fila(df)
    serie = _serie_margen_producto(df, producto_id)
    etiqueta = df.loc[df["producto_id"] == producto_id, "producto"].iloc[0]
    return proyectar_serie(serie, etiqueta, horizonte)


def proyectar_portafolio(df: pd.DataFrame, horizonte: int = HORIZONTE_DEFECTO) -> Proyeccion:
    df = agregar_indicadores_fila(df)
    return proyectar_serie(_serie_margen_portafolio(df), "Portafolio (margen promedio)", horizonte)


if __name__ == "__main__":
    from src.clean import clean
    from src.ingest import load_raw

    limpio, _ = clean(load_raw())
    p = proyectar_portafolio(limpio)
    print(f"{p.etiqueta}: pendiente {p.pendiente_mensual:+.2f} pts/mes, banda +/-{p.banda:.2f} pts")
    print("Ultimo historico:", f"{p.historico.iloc[-1]:.1f}%", "->", "proyeccion 3m:")
    print(p.futuro.round(2).to_string())
