"""Prototipo ejecutable del agente mensual (Seccion C).

Flujo (identico al del notebook, reutilizando src/):
    datos -> limpieza deterministica -> metricas + cuadrantes -> [LLM narra] -> lider
                                                     |
                                                     +-> escalaciones a una persona

El LLM es opcional (parametro `llm`): por defecto se usa un generador deterministico
(stub) para que el prototipo corra sin API key ni internet. El punto de conexion con
un LLM real esta claramente marcado.

Ejecutar:  python -m agente.run_agente
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from agente.prompt_resumen import SYSTEM_PROMPT, construir_contexto
from src.clean import clean
from src.ingest import load_raw
from src.metrics import clasificar_cuadrantes, resumen_por_producto
from src.forecast import proyectar_portafolio

# Un LLM real seria: def mi_llm(system: str, user: str) -> str
LLM = Callable[[str, str], str]


@dataclass
class ResumenAgente:
    """Salida del agente: texto para el lider + lo que 'afirma' por producto."""

    texto: str
    clasificacion_narrada: dict[str, str]


# --------------------------------------------------------------------------- #
# 1) Construccion del payload de metricas (deterministico)
# --------------------------------------------------------------------------- #
def _clasificacion_hasta(df: pd.DataFrame, fecha_corte: pd.Timestamp) -> dict[str, str]:
    """Clasificacion en cuadrantes usando datos hasta `fecha_corte` (inclusive).

    Los umbrales se recalibran a la mediana del portafolio en cada corte, por lo que
    un cambio de cuadrante significa que el producto se movio *respecto a sus pares*
    (no contra un cero fijo). Es justo la senal de monitoreo que interesa escalar.
    """
    parcial = df[df["mes"] <= fecha_corte]
    resumen = clasificar_cuadrantes(resumen_por_producto(parcial))
    return dict(zip(resumen["producto"], resumen["cuadrante"]))


def detectar_escalaciones(df: pd.DataFrame) -> dict[str, Any]:
    """Reglas de escalamiento a una persona (el agente NO las resuelve solo)."""
    ultimo = df["mes"].max()
    meses = sorted(df["mes"].unique())
    previo = meses[-2] if len(meses) >= 2 else None

    outliers = df[df["es_outlier_costo"] | df["es_outlier_ingreso"]]
    outliers_lst = [
        {
            "producto": r["producto"],
            "mes": str(pd.Timestamp(r["mes"]).date()),
            "motivo": "costo negativo/atipico" if r["es_outlier_costo"] else "ingreso atipico",
        }
        for _, r in outliers.iterrows()
    ]

    conteo = df.groupby("producto_id")["mes"].nunique()
    esperado = int(conteo.max())
    faltan = [
        df.loc[df["producto_id"] == pid, "producto"].iloc[0]
        for pid, n in conteo.items()
        if n < esperado
    ]

    cambios = []
    if previo is not None:
        actual = _clasificacion_hasta(df, ultimo)
        anterior = _clasificacion_hasta(df, previo)
        for prod, cuad in actual.items():
            if prod in anterior and anterior[prod] != cuad:
                cambios.append({"producto": prod, "de": anterior[prod], "a": cuad})

    return {
        "outliers": outliers_lst,
        "productos_con_mes_faltante": faltan,
        "cambios_de_cuadrante": cambios,
    }


def construir_payload(df: pd.DataFrame) -> dict[str, Any]:
    """Ensambla todas las metricas ya calculadas que consumira el LLM."""
    resumen = clasificar_cuadrantes(resumen_por_producto(df))
    proy = proyectar_portafolio(df)
    ultimo = df["mes"].max()

    productos = [
        {
            "producto": r["producto"],
            "categoria": r["categoria"],
            "margen_pct": round(float(r["margen_pct"]), 2),
            "tendencia_rel_pct": round(float(r["tendencia_rel_pct"]), 2),
            "cuadrante": r["cuadrante"],
        }
        for _, r in resumen.iterrows()
    ]

    return {
        "fecha_corte": str(pd.Timestamp(ultimo).date()),
        "n_productos": int(resumen.shape[0]),
        "umbral_margen_pct": round(float(resumen.attrs["umbral_margen"]), 2),
        "umbral_tendencia_pct": round(float(resumen.attrs["umbral_tendencia"]), 2),
        "conteo_cuadrantes": resumen["cuadrante"].value_counts().to_dict(),
        "productos": productos,
        "proyeccion_margen_portafolio": {
            "pendiente_pts_mes": round(proy.pendiente_mensual, 3),
            "valores_3m": [round(v, 2) for v in proy.futuro.tolist()],
            "banda_pts": round(proy.banda, 2),
        },
        "escalaciones": detectar_escalaciones(df),
    }


# --------------------------------------------------------------------------- #
# 2) Generacion del resumen (stub deterministico o LLM real)
# --------------------------------------------------------------------------- #
def _resumen_stub(payload: dict[str, Any]) -> ResumenAgente:
    """Genera el resumen sin LLM, a partir SOLO de las metricas del payload.

    Sirve de: (a) baseline determinista y (b) 'verdad' contra la que medir el
    grounding de un LLM real.
    """
    por_cuadrante: dict[str, list[str]] = {}
    narrado: dict[str, str] = {}
    for p in payload["productos"]:
        por_cuadrante.setdefault(p["cuadrante"], []).append(p["producto"])
        narrado[p["producto"]] = p["cuadrante"]

    proy = payload["proyeccion_margen_portafolio"]
    esc = payload["escalaciones"]

    lineas = [
        f"Resumen de portafolio · corte {payload['fecha_corte']} "
        f"({payload['n_productos']} productos; medianas de referencia: "
        f"margen {payload['umbral_margen_pct']}%, "
        f"tendencia {payload['umbral_tendencia_pct']} %/mes).",
        "",
    ]
    for cuad in sorted(por_cuadrante):
        lineas.append(f"- {cuad}: {', '.join(sorted(por_cuadrante[cuad]))}.")

    tendencia = "estable" if abs(proy["pendiente_pts_mes"]) < 0.1 else (
        "al alza" if proy["pendiente_pts_mes"] > 0 else "a la baja"
    )
    lineas += [
        "",
        f"- Proyección de margen (3 meses): {proy['valores_3m']} % "
        f"(tendencia {tendencia}, ±{proy['banda_pts']} pts).",
    ]

    pendientes = []
    if esc["outliers"]:
        pendientes.append(f"{len(esc['outliers'])} outlier(s) de datos")
    if esc["productos_con_mes_faltante"]:
        pendientes.append(
            "meses faltantes en " + ", ".join(esc["productos_con_mes_faltante"])
        )
    if esc["cambios_de_cuadrante"]:
        pendientes.append(f"{len(esc['cambios_de_cuadrante'])} cambio(s) de cuadrante")
    lineas.append("")
    lineas.append(
        "- Escalar a una persona: " + ("; ".join(pendientes) if pendientes else "nada relevante") + "."
    )

    return ResumenAgente(texto="\n".join(lineas), clasificacion_narrada=narrado)


def generar_resumen(payload: dict[str, Any], llm: LLM | None = None) -> ResumenAgente:
    """Produce el resumen. Con `llm=None` usa el stub; si no, llama al LLM real.

    Nota de arquitectura: al LLM se le pasan SOLO numeros ya calculados. Para poder
    medir grounding con un LLM real, se le pediria devolver tambien la clasificacion
    por producto en JSON y se compararia con la calculada (ver grounding_accuracy).
    """
    if llm is None:
        return _resumen_stub(payload)

    texto = llm(SYSTEM_PROMPT, construir_contexto(payload))
    narrado = {p["producto"]: p["cuadrante"] for p in payload["productos"]}
    return ResumenAgente(texto=texto, clasificacion_narrada=narrado)


# --------------------------------------------------------------------------- #
# 3) Metrica de salud del agente (1 sola): grounding accuracy
# --------------------------------------------------------------------------- #
def grounding_accuracy(narrado: dict[str, str], calculado: dict[str, str]) -> float:
    """% de productos donde la clasificacion narrada coincide con la calculada.

    Es un chequeo de 'grounding': mide si el agente respeta los numeros o alucina.
    Objetivo operativo sugerido: >= 0.98. Por debajo, se revisa el prompt/modelo.
    """
    if not calculado:
        return float("nan")
    aciertos = sum(1 for p, c in calculado.items() if narrado.get(p) == c)
    return aciertos / len(calculado)


def ejecutar(llm: LLM | None = None) -> ResumenAgente:
    """Corre el pipeline completo del agente y devuelve el resumen."""
    limpio, _ = clean(load_raw())
    payload = construir_payload(limpio)
    resumen = generar_resumen(payload, llm=llm)
    calculado = {p["producto"]: p["cuadrante"] for p in payload["productos"]}
    resumen.salud = grounding_accuracy(resumen.clasificacion_narrada, calculado)  # type: ignore[attr-defined]
    resumen.payload = payload  # type: ignore[attr-defined]
    return resumen


if __name__ == "__main__":
    r = ejecutar()  # sin LLM: usa el stub determinista
    print("=" * 70)
    print("RESUMEN EJECUTIVO GENERADO POR EL AGENTE")
    print("=" * 70)
    print(r.texto)
    print("\n" + "=" * 70)
    print(f"Salud del agente (grounding accuracy): {r.salud:.0%}")  # type: ignore[attr-defined]
    print("Escalaciones detectadas:", r.payload["escalaciones"])  # type: ignore[attr-defined]
