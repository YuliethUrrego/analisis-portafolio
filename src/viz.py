"""La UNA visualizacion del entregable (Seccion B).

Un mapa de cuadrantes que un lider entiende en 30 segundos:
  eje X = margen % (rentabilidad)      eje Y = tendencia de ingresos (%/mes)
  tamano de burbuja = ingresos promedio.

Las lineas divisorias son las MEDIANAS de margen y de tendencia del portafolio
(no ceros fijos): asi cada eje discrimina "por encima / por debajo del portafolio",
que es la lectura accionable cuando todos los productos crecen.

Los cuadrantes son NIVELES DE ATENCION (diagnostico, no accion):
  Prioridad alta | Sostener | Observar | Revisar.
La decision (invertir, ajustar, etc.) la toma el negocio; el tablero solo describe
el estado. Esta figura es la conclusion visual del encuadre de la Seccion A.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin ventana; genera el PNG del entregable
import matplotlib.pyplot as plt

from src.clean import clean
from src.ingest import load_raw
from src.metrics import clasificar_cuadrantes, resumen_por_producto

RUTA_FIGURA = Path(__file__).resolve().parent.parent / "docs" / "portafolio_cuadrantes.png"

# Colores por nivel de atencion (semaforo): verde salud alta -> rojo a revisar.
# La clave es la primera palabra de la etiqueta del nivel.
_COLORES = {
    "Prioridad": "#2e7d32",
    "Observar": "#f9a825",
    "Sostener": "#ef6c00",
    "Revisar": "#c62828",
}


def _color(cuadrante: str) -> str:
    return _COLORES[cuadrante.split(" ")[0]]


def grafico_cuadrantes(resumen, ruta: Path = RUTA_FIGURA):
    """Dibuja y guarda el scatter de cuadrantes. Devuelve la figura de matplotlib."""
    umbral_margen = resumen.attrs.get("umbral_margen", resumen["margen_pct"].median())
    umbral_tendencia = resumen.attrs.get("umbral_tendencia", resumen["tendencia_rel_pct"].median())

    fig, ax = plt.subplots(figsize=(11, 7))

    tam = resumen["ingresos_prom"]
    tam_norm = 120 + (tam - tam.min()) / (tam.max() - tam.min() + 1e-9) * 900

    for _, fila in resumen.iterrows():
        ax.scatter(
            fila["margen_pct"],
            fila["tendencia_rel_pct"],
            s=tam_norm.loc[fila.name],
            color=_color(fila["cuadrante"]),
            alpha=0.75,
            edgecolors="white",
            linewidths=1.2,
            zorder=3,
        )
        ax.annotate(
            fila["producto"],
            (fila["margen_pct"], fila["tendencia_rel_pct"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            zorder=4,
        )

    ax.axvline(umbral_margen, color="#555", linestyle="--", linewidth=1, zorder=1)
    ax.axhline(umbral_tendencia, color="#555", linestyle="--", linewidth=1, zorder=1)

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    etiquetas = [
        (xlim[1], ylim[1], "PRIORIDAD ALTA\nmargen alto · crece rápido", "right", "top", "#2e7d32"),
        (xlim[0], ylim[1], "OBSERVAR\nmargen bajo · crece rápido", "left", "top", "#f9a825"),
        (xlim[1], ylim[0], "SOSTENER\nmargen alto · crece lento", "right", "bottom", "#ef6c00"),
        (xlim[0], ylim[0], "REVISAR\nmargen bajo · crece lento", "left", "bottom", "#c62828"),
    ]
    for x, y, txt, ha, va, col in etiquetas:
        ax.text(x, y, txt, ha=ha, va=va, fontsize=9, color=col, alpha=0.55, fontweight="bold")

    ax.set_xlabel("Margen promedio (%)  →  rentabilidad", fontsize=11)
    ax.set_ylabel("Tendencia de ingresos (%/mes)  →  crecimiento", fontsize=11)
    ax.set_title(
        "Salud del portafolio: dónde invertir esfuerzo de diseño\n"
        f"(líneas = medianas del portafolio: margen {umbral_margen:.1f}%, "
        f"tendencia {umbral_tendencia:.2f} %/mes; burbuja = ingresos promedio)",
        fontsize=12,
    )
    ax.grid(True, linestyle=":", alpha=0.35, zorder=0)
    fig.tight_layout()

    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    return fig


def construir_resumen():
    """Pipeline completo: ingest -> clean -> metrics -> clasificacion."""
    limpio, log = clean(load_raw())
    resumen = clasificar_cuadrantes(resumen_por_producto(limpio))
    return limpio, resumen, log


if __name__ == "__main__":
    _, resumen, _ = construir_resumen()
    grafico_cuadrantes(resumen)
    print(f"Figura guardada en: {RUTA_FIGURA}")
    print(resumen["cuadrante"].value_counts().to_string())
