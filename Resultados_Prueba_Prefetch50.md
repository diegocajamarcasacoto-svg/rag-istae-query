# Prueba de un factor: `prefetch_k` 20 frente a 50

> **Nota (2026-12-03):** `eval_recall_retrieve.py` conserva solo LB-1 y LB-2 en C; las variantes de esta prueba ya no están en el script. Los scripts eliminados en la limpieza se pueden recuperar del historial de git (commit `3c49fbf`).

**Fecha:** 2026-11-14 · **Rama:** `mejoras-recuperacion` · **Gold Standard:** v4, 50 preguntas · **Sin LLM.**

**Resultado:** se mantiene `prefetch_k` = **20**. Con 50, el techo de candidatos sube de 0,78 a 0,80, pero las fuentes recuperadas entran en las posiciones 6–20 de los candidatos y no llegan al Top-5. Recall@3, Recall@5 y el contexto final quedan prácticamente iguales (diferencias de ±0,01–0,02, sin significación), y en C la norma de mayor rango llega algo menos (0,96 → 0,92).

## Diseño

| | |
|---|---|
| Motivación | `Diagnostico_Fuentes_Perdidas.md`: 5 fuentes quedaban justo después del corte (grupo A) y 8 aparecían en una sola de las listas (grupo B). |
| Factor | `prefetch_k`, los resultados de cada buscador (E5 y BM25) antes de la fusión RRF: 20 (LB-1) frente a 50. |
| Fijo | 20 candidatos, `top_k` 5, RRF k = 60, sin rerank, contexto por artículos, capa jerárquica de LB-1. En C, la búsqueda jerárquica usa `max(prefetch_k, 20)`, así que también se amplía. |
| Control | B y C sin rerank con `prefetch_k` 20, ejecutados en la misma corrida. Reproducen exactamente los valores de la evaluación anterior (C: Recall@3 0,59; MRR 0,651). |
| Diferencia con la Prueba 5 | La Prueba 5 cambió `prefetch_k` y `candidate_k` juntos (20 → 50) y con rerank. Aquí solo se amplía cada lista, con 20 candidatos y sin rerank. |
| Medida | Métricas por artículos deduplicados (`eval_recall_retrieve.py`); comparación pareada con Wilcoxon. |

## Resultados

| Métrica (50 preguntas) | B · pf 20 | B · pf 50 | C · pf 20 | C · pf 50 |
|---|---|---|---|---|
| Recall@20 candidatos (techo) | 0,78 | **0,80** | 0,78 | **0,80** |
| Recall@1 | 0,37 | 0,37 | 0,37 | 0,37 |
| Recall@3 | 0,59 | 0,60 | 0,59 | 0,60 |
| Recall@5 | 0,69 | 0,68 | 0,69 | 0,68 |
| MRR | 0,645 | 0,636 | 0,651 | 0,642 |
| Recall fuentes (contexto) | 0,69 | 0,68 | 0,75 | 0,73 |
| Recall artículos (contexto) | 0,587 | 0,601 | 0,628 | 0,636 |
| Norma de mayor rango en contexto (jerarquía) | 0,44 | 0,40 | **0,96** | 0,92 |
| Art. de mayor rango en contexto (jerarquía) | 0,32 | 0,36 | 0,52 | 0,52 |
| Tiempo por consulta | 0,55 s | 0,68 s | 1,62 s | 1,66 s |

Comparación pareada (variante frente a control): en todas las métricas, la variante gana o pierde en 1 a 4 preguntas y empata en 44 a 50. Ningún p-valor baja de 0,3.

## Qué cambió, pregunta a pregunta

- **Entran a los candidatos:** Q08 (F2) y Q46 (F1 y F2), del grupo A del diagnóstico. Q36 F1 y Q45 F1, también del grupo A, no entran.
- **Salen de los candidatos:** Q34 pierde una fuente. Las listas más largas traen fragmentos que solo aparecían en una de ellas y desplazan a otros en la fusión.
- **Cambia el Top-5:** mejora Q27 (llega el artículo de mayor rango) y Q35 (Recall@3); empeoran Q06 y Q44 (pierden una fuente del contexto). En C, Q45 pierde la norma de mayor rango.
- Las fuentes recuperadas (Q08, Q46) quedan fuera del Top-5, así que no llegan al LLM.

## Interpretación

1. **La profundidad no es el cuello de botella.** Con más resultados por lista entran a los candidatos 2 de las 5 fuentes del grupo A, pero con baja prioridad en la fusión RRF. El problema de fondo es la **representación** (cómo se parecen la pregunta y el artículo), no cuántos resultados se miran. Esto coincide con la Prueba 5, por otra vía.
2. **Ampliar las listas también agrega ruido:** entran fragmentos que solo un buscador considera relevantes y desplazan a otros (Q34, Q06, Q44, Q45).
3. **Con el criterio acordado (si no mejora, no se cambia),** `prefetch_k` queda en 20.
4. **Hipótesis que deja abierta:** con `prefetch_k` 50 el techo es 0,80 y Recall@5 es 0,68. Esa brecha de 0,12 no se cierra mirando más resultados, sino pasando más artículos al contexto (`top_k`) o mejorando el orden. Ninguna de las dos se prueba aquí.

## Archivos

- Script: `scripts/eval_recall_retrieve.py run --variants B-sin-rerank,C-sin-rerank,B-sin-rerank-pf50,C-sin-rerank-pf50 --out-dir logs/prefetch50 --workbook Pruebas_Prefetch50.xlsx`
- Resultados (fuera de git): `logs/prefetch50/Pruebas_Prefetch50.xlsx`, `resultados.jsonl` y `logs/prefetch50_ejecucion.log`.
