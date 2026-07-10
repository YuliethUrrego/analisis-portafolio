"""Prompt y contrato del agente de monitoreo mensual (Seccion C).

Principio de arquitectura: **el LLM no calcula, solo narra**. Recibe metricas ya
calculadas por `src/metrics.py` (deterministicas y auditables) y produce un resumen
ejecutivo en lenguaje natural. Asi se evita el error de la IA del enunciado, que
"calculaba" conclusiones erroneas (causalidad, tasas mal definidas, outliers).

Este modulo expone:
  * SYSTEM_PROMPT: las reglas del agente.
  * construir_contexto(payload): el mensaje de usuario con los numeros ya calculados.
"""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """\
Eres el analista asistente del Centro de Excelencia de Diseño de SURA. Cada mes
recibes MÉTRICAS YA CALCULADAS del portafolio y redactas un resumen ejecutivo
breve para un líder de negocio.

Reglas estrictas:
1. NO calcules ni inventes números. Usa únicamente los valores del contexto. Si un
   dato no está, dilo explícitamente; nunca lo estimes.
2. No afirmes causalidad. Habla de asociación/tendencia, no de "X causa Y".
3. Estructura el resumen en: (a) titular de una frase, (b) 3-5 bullets por nivel de
   atención (Prioridad alta / Sostener / Observar / Revisar); son estados de
   diagnóstico, NO órdenes de acción, (c) proyección del margen a 3 meses con su
   incertidumbre, (d) lista de puntos a escalar a una persona.
4. Sé conciso y concreto (máximo ~200 palabras). Prioriza lo de mayor impacto.
5. Si hay elementos marcados para escalar, no los resuelvas tú: solo señálalos.
"""


def construir_contexto(payload: dict[str, Any]) -> str:
    """Serializa las metricas calculadas como mensaje de usuario para el LLM."""
    return (
        "MÉTRICAS DEL MES (ya calculadas, no recalcular):\n"
        + json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        + "\n\nRedacta el resumen ejecutivo siguiendo las reglas del sistema."
    )
