# SURA - Salud del portafolio del Centro de Excelencia de Diseno

Entregable de la prueba tecnica: analisis acotado, repetible y accionable del
portafolio de productos para decidir **donde invertir esfuerzo de diseno**.

## Que hay aqui

```
analisis-portafolio/
├── notebook_analisis.ipynb     # orquesta el pipeline y muestra la viz (no calcula)
├── requirements.txt
├── data/
│   └── portafolio.xlsx         # fuente provista (se lee tal cual)
├── src/
│   ├── ingest.py               # carga + parseo de fechas seriales de Excel
│   ├── clean.py                # reglas de limpieza documentadas y reproducibles
│   ├── metrics.py              # margen %, costo/afiliado, tendencia, cuadrantes
│   ├── forecast.py             # proyeccion lineal a 3 meses del margen (norte)
│   └── viz.py                  # la unica visualizacion (scatter de cuadrantes)
├── agente/
│   ├── prompt_resumen.py       # prompt + logica del agente (Seccion C)
│   └── run_agente.py           # prototipo ejecutable, LLM en stub (pluggable)
└── docs/
    └── respuestas_A_C_D.md     # documento corto (<= 3 paginas): A, C y D
```

## Como ejecutar

```bash
python -m pip install -r requirements.txt

# Pipeline completo desde consola (genera la visualizacion en docs/):
python -m src.viz

# Prototipo del agente mensual (Seccion C), sin API key ni internet:
python -m agente.run_agente
```

O abrir `notebook_analisis.ipynb` y ejecutar de arriba a abajo.

## Decision central

Indicador **norte = Margen % = (ingresos - costos) / ingresos**. Se cruza siempre
con la **tendencia de ingresos** para no premiar rentabilidad que se esta apagando
ni castigar productos estrategicos en crecimiento. El detalle de encuadre,
diseno del agente y uso critico de IA esta en `docs/respuestas_A_C_D.md`.
