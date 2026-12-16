# Prueba de un factor: `top_k` 5 frente a 8

> **Nota (2026-12-03):** `eval_recall_retrieve.py` conserva solo LB-1 y LB-2 en C; las variantes de esta prueba ya no están en el script. Los scripts eliminados en la limpieza se pueden recuperar del historial de git (commit `3c49fbf`).

**Fecha:** 2026-11-14 · **Rama:** `mejoras-recuperacion` · **Gold Standard:** v4, 50 preguntas · **Sin LLM.**

**Resultado:** se mantiene `top_k` = **5**. En C, la arquitectura integrada en la app, pasar 8 fragmentos base no mejora el contexto (recall de fuentes 0,75 → 0,75), cuesta un 31 % más de tokens y baja la precisión. En B la mejora es pequeña (recall de fuentes 0,69 → 0,71, 2 preguntas, p = 0,16), a cambio de un 53 % más de tokens.

## Diseño

| | |
|---|---|
| Motivación | Entre el techo de candidatos (0,78) y Recall@5 (0,69) hay 9 puntos. La Prueba de `prefetch_k` 50 mostró que ese margen no se cierra mirando más resultados; la hipótesis era cerrarlo pasando más artículos al contexto. |
| Factor | `top_k`, los fragmentos base (en orden RRF) que se suben a su artículo y pasan al contexto: 5 (LB-1) frente a 8. |
| Fijo | Sin rerank, `prefetch_k` = `candidate_k` = 20, RRF k = 60, presupuesto de contexto de 4.000 tokens y capa jerárquica de LB-1. |
| Control | B y C sin rerank con `top_k` 5, en la misma corrida. Reproducen los valores anteriores. |
| Nota | Recall@1/3/5 y MRR no pueden cambiar por construcción, porque el orden de los primeros 5 es el mismo. Lo que se mide es el **contexto completo** que recibe el LLM. |

## Resultados

| Métrica (50 preguntas) | B · k 5 | B · k 8 | C · k 5 | C · k 8 |
|---|---|---|---|---|
| Artículos en contexto | 4,6 | 7,1 | 7,0 | 9,5 |
| Recall fuentes (contexto) | 0,69 | **0,71** | 0,75 | 0,75 |
| Recall artículos (contexto) | 0,587 | 0,604 | 0,628 | 0,631 |
| Precisión artículos (contexto) | 0,27 | 0,18 | 0,20 | 0,15 |
| Norma de mayor rango en contexto (jerarquía) | 0,44 | **0,60** | **0,96** | 0,92 |
| Art. de mayor rango en contexto (jerarquía) | 0,32 | 0,36 | 0,52 | 0,48 |
| Tokens de contexto (promedio / máximo) | 1.658 / 3.557 | 2.531 / 3.917 | 3.264 / 6.190 | 4.284 / 6.550 |
| Tiempo por consulta | 0,74 s | 0,72 s | 1,55 s | 1,63 s |

Por estrato, el recall de fuentes en el contexto de las directas no cambia (0,88 en las cuatro variantes). En jerarquía, B sube de 0,50 a 0,54 y C queda en 0,62.

Comparación pareada (variante frente a control):
- **B:** el recall de fuentes gana en 2 preguntas, pierde en 0 y empata en 48 (p = 0,157). El de artículos gana en 3, pierde en 0 y empata en 47 (p = 0,102).
- **C:** el recall de fuentes gana en 1 y pierde en 1. El de artículos gana en 2 y pierde en 1 (p = 1,0).

## Qué cambió, pregunta a pregunta

- **B mejora** en Q32 (llegan la segunda fuente y el artículo de mayor rango) y en Q38 (llega una fuente). Además, en Q29, Q48 y Q49 llega la norma de mayor rango, y en Q47 un artículo esperado más.
- **C mejora** en Q38 y Q47, y **empeora** en Q45: pierde la segunda fuente y la norma de mayor rango. La causa no se investigó; es probable que los artículos base adicionales cambien desde qué normas sube la capa jerárquica o compitan por el presupuesto.

## Interpretación

1. **Las fuentes que faltan no están en las posiciones 6–8.** Pasar más fragmentos casi no agrega fuentes esperadas: la mayoría de las que están entre los candidatos y no llegan al contexto están más abajo, y las demás ni siquiera son candidatas.
2. **En C, la capa jerárquica ya cubre lo que B gana con más artículos.** La mejora de B en la norma de mayor rango (0,44 → 0,60) es justamente la función de C, que la logra mejor (0,96) sin agregar artículos base.
3. **El costo crece más que el beneficio.** Son 2,4–2,5 artículos más por consulta, un 31–53 % más de tokens y una precisión entre 5 y 9 puntos más baja. Cada artículo extra es ruido potencial para el LLM.
4. **Con el criterio acordado,** `top_k` queda en 5 en las dos arquitecturas.

## Conclusión de las pruebas de parámetros

Con esta prueba, los tres parámetros de recuperación con más margen ya se probaron, y ninguno mejora C de forma relevante:

| Prueba | Resultado |
|---|---|
| Rerank sí/no | Sin rerank, igual o mejor y unas 6 veces más rápido. |
| `prefetch_k` 20 → 50 | El techo sube 0,02, pero no llega al contexto. |
| `top_k` 5 → 8 | Sin cambio en C; mejora marginal en B, con más tokens. |

El límite está en la **representación** (cómo se parecen la pregunta y el artículo), como indicó `Diagnostico_Fuentes_Perdidas.md`. La mejora siguiente debe atacar eso: la colección v2 con encabezados de contexto e índice sin tildes, o la reformulación de la consulta.

## Archivos

- Script: `scripts/eval_recall_retrieve.py run --variants B-sin-rerank,C-sin-rerank,B-sin-rerank-k8,C-sin-rerank-k8 --out-dir logs/topk8 --workbook Pruebas_TopK8.xlsx`
- Resultados (fuera de git): `logs/topk8/Pruebas_TopK8.xlsx`, `resultados.jsonl` y `logs/topk8_ejecucion.log`.
