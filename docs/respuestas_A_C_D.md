# Prueba técnica · Centro de Excelencia de Diseño (SURA)
### Respuestas de las secciones A, C y D

> El análisis completo, el código y la visualización (Sección B) están en `notebook_analisis.ipynb`. Todos los números citados aquí salen de ese pipeline.

---

## Sección A · Encuadre y pensamiento sistémico

**1. Problema real y pregunta de negocio.**

El problema central es **asignar capacidad de diseño donde genere más rentabilidad sostenible**, no solo monitorear el crecimiento. La pregunta correcta: ¿qué productos tienen margen sano y crecen, y cuáles drenan margen a pesar de crecer?

*Dos supuestos que debo validar antes de usar los resultados:*

- **(S1)** El costo de −$276M en `Estética Facial` (ene-2025) se trató como error de registro o reversión contable. Validación: confirmar con finanzas si es reversión; si lo es, decidir si se reclasifica.
- **(S2)** `afiliados` representa usuarios activos (stock), no altas del mes. Validación: revisar si la serie es acumulativa; de ello depende si "costo por afiliado" mide costo unitario o costo por alta.

**2. Variables, indicador norte y su riesgo.**

```
ingresos ─┐
          ├─► margen % = (ingresos − costos)/ingresos   ← NORTE
costos  ──┘
afiliados ─► costo por afiliado (eficiencia operativa)
mes       ─► tendencia de ingresos (momentum de crecimiento)
```

**Norte elegido: margen %**, porque es comparable entre productos de distinto tamaño y conecta directo con la decisión de asignación.
**Riesgo:** optimizarlo solo podría incentivar recortar cobertura o descuidar productos que aún crecen con margen bajo. Por eso el margen siempre se cruza con la tendencia de ingresos en el mapa de cuadrantes.

**Calibración de umbrales:** los cuadrantes se dividen en la **mediana del portafolio** en ambos ejes (margen ≈ 39,0%; tendencia ≈ 1,20 %/mes), no en ceros fijos. El motivo: los 15 productos crecen (tendencia > 0), así que un umbral en 0 dejaría el eje de tendencia sin poder discriminante. Con la mediana, cada eje indica si el producto está por encima o por debajo del portafolio, lo que sí reparte los 15 productos en los cuatro cuadrantes. El umbral es configurable: si en el futuro hay productos en caída, se ajusta a 0 sin modificar el resto del pipeline.

**3. Fuera de alcance.**

Estacionalidad, modelos ARIMA/ML e inferencia causal. Con 17–18 puntos mensuales por producto no son estadísticamente defendibles. Se prioriza un entregable pequeño, auditable y explicable.

---

## Sección C · Diseño del agente de monitoreo

**Arquitectura — el LLM narra, el código calcula.**

```
datos mensuales
   │
   ▼
limpieza determinista (src/clean.py)        ← reglas fijas, auditables
   │
   ▼
métricas + niveles de atención (src/metrics.py)  ← todos los números salen de aquí
   │
   ├──────────────► LLM redacta el resumen ejecutivo ──► líder
   │
   └── outlier nuevo / mes faltante / cambio de nivel ──► escala a una persona
```

El LLM recibe **solo los números ya calculados**; no hace cálculos propios. Esto evita el error del fragmento del enunciado, donde la IA calculaba cifras incorrectas. El prototipo corre sin API key (`agente/run_agente.py`); tiene un punto de conexión `llm=` para conectar un modelo real.

**Prompt principal** (completo en `agente/prompt_resumen.py`):
> Eres el analista asistente del Centro de Excelencia de Diseño. Recibes métricas ya calculadas y redactas un resumen ejecutivo. Reglas: (1) usa solo los números del contexto, sin calcular; (2) habla de asociación/tendencia, nunca de causalidad; (3) estructura: titular → bullets por nivel de atención → proyección a 3 meses con incertidumbre → puntos a escalar; (4) máx ~200 palabras; (5) señala lo que hay que escalar, no lo resuelvas.

**Qué decide solo el agente:** asignar a cada producto un nivel de atención —Prioridad alta / Sostener / Observar / Revisar— relativo a las medianas del portafolio, y redactar el resumen mensual. Las etiquetas son **descriptivas** (diagnóstico de estado), la acción la decide el negocio.

**Qué escala a una persona:** (a) outlier nuevo (ej. costo negativo), (b) mes faltante, (c) producto que cambia de nivel respecto al mes anterior. Los umbrales se recalibran a la mediana cada mes, así que un cambio de nivel indica movimiento *frente al resto del portafolio*. En la corrida actual el agente identificó correctamente: 2 outliers, el mes faltante de `ARL Empresas` y 3 cambios de nivel (`Salud Animal Senior`, `Movilidad Flotas`, `Vida Ahorro`).

**Métrica de salud del agente (una sola): *grounding accuracy*** = % de productos donde la clasificación que el agente narra coincide con la calculada en código. Detecta si el agente respeta los números o genera conclusiones que no están en los datos. Objetivo operativo: ≥ 98%. Resultado en la corrida actual: **100%**.

---

## Sección D · Uso crítico de IA

**8. Cómo usé IA en esta prueba.**
La usé para acelerar código repetitivo (parsers, visualizaciones), redactar y estructurar este documento, y contrastar decisiones de limpieza. Las decisiones técnicas (elección del norte, reglas de limpieza, alcance, umbrales) y la verificación numérica de cada resultado son propias; validé toda salida contra los datos.

**9. Errores en el fragmento de análisis generado por IA.** Encontré tres, todos refutados con datos (ver celda "Sección D" en el notebook):

**Error 1 — Confunde correlación con causalidad.**
> *El fragmento afirma:* "Salud Animal tiene más afiliados y mayor margen; por lo tanto, aumentar afiliados *causa* mayor margen."

Dos problemas: (a) correlación no implica causalidad (más afiliados también puede elevar costos), y (b) el dato es incorrecto. Al calcular por categoría: mayor margen → **Riesgos Laborales (40,18%)**, más afiliados → **Riesgos Laborales (1.407)**. Salud Animal tiene margen 39,07% y 1.023 afiliados promedio; no lidera en ninguno de los dos ejes. *Detección: ordenar categorías por margen y afiliados.*

**Error 2 — Fórmula de tasa de crecimiento incorrecta.**
> *El fragmento afirma:* "La tasa de crecimiento mensual fue del 45%, calculada como la suma de ingresos de todos los meses dividida entre el número de productos."

Esa operación da **≈ $4.865 millones**, un promedio de ingresos en pesos, no una tasa ni un porcentaje. La tasa mensual real (promedio de variaciones intermensuales, `pct_change`) es **≈ 1,98%**. *Detección: revisar unidades; pesos ÷ productos ≠ porcentaje.*

**Error 3 — Conclusión a partir de un único valor atípico.**
> *El fragmento afirma:* "Vida Individual es el más rentable porque tuvo un mes de $980M de ingresos."

Ese mes de $980M está marcado como outlier en la limpieza y excluido de los promedios. Rentabilidad es margen sostenido, no un pico puntual. Por margen real del período, Vida Individual queda **#3 de 15 (41,71%)**, buen resultado, pero no el primero, y el argumento ignora completamente los costos de ese mes. *Detección: el detector de outliers ya había señalado ese valor; ordenar por margen contradice la afirmación.*
