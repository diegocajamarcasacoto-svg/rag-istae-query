# Resultados: colección v2 (encabezado de contexto, normalización sin tildes y stemming)

> **Nota (2026-12-03):** las variantes V0 a V5L y el stemming ya no están en el código. Su versión, que no llegó a commitearse, está en `logs/v2/codigo_variantes_v2.zip` (fuera de git).

**Fecha:** 2026-11-19/20 · **Rama:** `mejoras-recuperacion` · **Arquitectura:** C sin rerank (la publicada) · **Gold Standard:** v4, 50 preguntas, originales y sin tildes · **Sin LLM.**

**Resultado:**
- **LB-2** (encabezado de contexto en el vector y en el índice léxico, con normalización sin tildes) es la mejor variante y se adopta como línea base. Con las preguntas originales:
  - Recall@3 sube de 0,59 a 0,65 y el MRR de 0,651 a 0,705;
  - el **artículo de mayor rango** llega en el 72 % de las preguntas de jerarquía (52 % en LB-1);
  - usa un 9 % menos de tokens.
- **Sin tildes,** LB-2 conserva su rendimiento (Recall@3 0,63), mientras que LB-1 cae (0,54).
- **La normalización sin tildes (V1)** es la única mejora estadísticamente significativa con preguntas sin tildes.
- **El stemming (V5) no suma** y se descarta.
- Recall@3 sigue por debajo del umbral de la hipótesis (0,80).

Diseño y criterios: `docs/plan_coleccion_v2.md`. Construcción: `rag_istae_ingestion/scripts/lb2_build_collection.py` con `config/collections/istae_chunks_e5_v2.json`.

## 1. Construcción y control

- **Colección `istae_chunks_e5_v2`:** 9.623 puntos, los mismos fragmentos, `chunk_id` y payload de LB-1, construida en 45 min en CPU.
  - Vectores: `e5`, copiado de LB-1, y `e5_ctx`, con el encabezado.
  - Campos de texto: `text`, `text_fold`, `text_ctx_fold` y `text_ctx_stem`.
- **Verificaciones:**
  - LB-1 intacta frente al respaldo `storage/backups/qdrant_2026-11-19_antes_v2/`: 0 vectores y 0 payloads distintos;
  - `units.jsonl` sin cambios (sha256 `2079998a…`);
  - **V0 reproduce LB-1 en las 50 preguntas**, con contexto y Top-5 idénticos, lo que valida la colección nueva.

## 2. Resultados con las preguntas originales (C sin rerank)

| Variante | Vector + campo | Techo R@20 | R@1 | R@3 | R@5 | MRR | Recall fuentes (ctx) | Recall artículos (ctx) | Precisión | Norma mayor | **Art. mayor** | Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LB-1 = V0 | e5 + text | 0,78 | 0,37 | 0,59 | 0,69 | 0,651 | 0,75 | 0,628 | 0,197 | **0,96** | 0,52 | 3.264 |
| V1 sin tildes | e5 + text_fold | 0,78 | 0,37 | 0,59 | 0,68 | 0,654 | 0,73 | 0,588 | 0,186 | 0,92 | 0,52 | 3.307 |
| V2 enc. denso | e5_ctx + text_fold | 0,82 | 0,40 | 0,64 | 0,71 | 0,704 | 0,72 | 0,601 | 0,209 | 0,88 | 0,56 | 3.225 |
| V3 enc. léxico | e5 + text_ctx_fold | 0,80 | 0,40 | 0,61 | 0,69 | 0,684 | 0,74 | 0,622 | 0,199 | 0,92 | 0,60 | 3.301 |
| **LB-2 enc. completo** | **e5_ctx + text_ctx_fold** | 0,82 | **0,42** | **0,65** | 0,71 | **0,705** | **0,76** | **0,646** | **0,238** | 0,92 | **0,72** | **2.980** |
| V5 stemming | e5_ctx + text_ctx_stem | **0,84** | 0,43 | 0,65 | 0,73 | 0,706 | 0,73 | 0,618 | 0,223 | 0,84 | 0,56 | 3.155 |
| V5L stem. léxico | e5 + text_ctx_stem | 0,82 | 0,38 | 0,63 | 0,72 | 0,666 | 0,74 | 0,632 | 0,198 | 0,88 | 0,56 | 3.361 |

Recall@3 por subconjunto, LB-1 → LB-2: Q01–Q30 (validadas) de 0,700 a 0,750; Q31–Q50 (borrador) de 0,425 a 0,500.

**Comparaciones pareadas (cada variante frente a la anterior de la cadena):**
- V1 frente a V0: neutra (Recall@3 1/1/48; recall de fuentes 0/2/48).
- V2 frente a V1: RR significativo (9/3/38, p = 0,037).
- V3 frente a V1: Recall@3 4/2/44, RR 10/3/37 (p = 0,22).
- LB-2 frente a V1: Recall@3 8/3/39 (p = 0,19), RR 14/6/30 (p = 0,21) y recall de fuentes 5/3/42.
- V5 frente a LB-2: Recall@3 6/5/39 (p = 1,0); recall de fuentes 2/4/44.

**LB-2 frente a LB-1, pregunta por pregunta:**
- Recall@3: gana en Q07, Q09, Q10, Q29, Q32, Q34, Q35 y Q45; pierde en Q08, Q14, Q28 y Q50.
- Techo: entran Q30, Q36, Q45 y Q46, cuatro de las fuentes perdidas del diagnóstico; sale Q27, aunque en el contexto final de Q27 sí llega `EXT02-art43`.
- **Artículo de mayor rango:** gana en Q27, Q29, Q30, Q40 y Q46, y no pierde en ninguna. En Q27 llega `EXT02-art43` (los 10 años del RRA) **sin rerank**.
- Norma de mayor rango: gana en Q43; pierde en Q35 y Q44.

## 3. Resultados con preguntas sin tildes (conservan la ñ)

| Variante | Techo | R@3 | R@5 | MRR | Recall fuentes (ctx) | Recall artículos (ctx) | Norma mayor | Art. mayor | R@3 sin tildes − original |
|---|---|---|---|---|---|---|---|---|---|
| LB-1 = V0 | 0,76 | 0,54 | 0,58 | 0,579 | 0,63 | 0,509 | 0,92 | 0,48 | **−0,05** |
| V1 | 0,79 | 0,60 | 0,69 | 0,675 | 0,73 | 0,611 | 0,92 | 0,52 | +0,01 |
| V2 | 0,81 | 0,65 | 0,72 | 0,715 | 0,73 | 0,605 | 0,88 | 0,60 | +0,01 |
| V3 | 0,81 | 0,61 | 0,67 | 0,675 | 0,74 | 0,627 | 0,88 | 0,64 | 0,00 |
| **LB-2** | 0,82 | 0,63 | 0,68 | 0,678 | 0,71 | 0,609 | 0,88 | **0,64** | −0,02 |
| V5 | 0,84 | 0,65 | 0,69 | 0,728 | 0,71 | 0,602 | 0,88 | 0,56 | 0,00 |
| V5L | 0,84 | 0,64 | 0,73 | 0,673 | 0,75 | 0,638 | 0,88 | 0,56 | +0,01 |

**V1 frente a V0 sin tildes** es la única mejora significativa de la prueba:
- recall de fuentes en el contexto: de 0,63 a 0,73 (7/1/42, p = 0,026);
- recall de artículos: de 0,509 a 0,611 (12/1/37, p = 0,006);
- RR: de 0,579 a 0,675 (13/3/34, p = 0,027).

Sin normalizar, quien escribe sin tildes pierde 12 puntos de recall de fuentes; con V1 no pierde nada.

## 4. Decisión según los criterios fijados de antemano

| Factor | Criterio | Resultado | Decisión |
|---|---|---|---|
| **Normalización sin tildes (V1)** | No empeorar con preguntas originales y mejorar sin tildes | Originales: igual en Recall@3 y MRR, −0,02 en recall de fuentes (2 preguntas). Sin tildes: +0,10 en recall de fuentes (significativo). | **Se adopta** |
| **Encabezado de contexto (LB-2)** | Subir techo o Recall@3 de forma consistente sin bajar la norma de mayor rango frente a su control (V1) | Techo 0,78 → 0,82; Recall@3 0,59 → 0,65 (8/3); norma mayor 0,92 → 0,92; artículo de mayor rango 0,52 → 0,72 | **Se adopta (LB-2)** |
| **Stemming (V5)** | Sumar algo después de LB-2 | Originales: Recall@3 igual, recall de fuentes −0,03, norma mayor 0,92 → 0,84. Sin tildes: MRR +0,05, sin diferencia significativa. | **No se adopta** (se conserva el campo en la colección para comparaciones) |

**Línea base LB-2 (adoptada):** colección `istae_chunks_e5_v2`, vector `e5_ctx`, campo `text_ctx_fold`, consulta `fold`, sin rerank y el resto de LB-1.

## 5. Limitaciones

- **Ninguna mejora de LB-2 frente a su control (V1) es significativa por sí sola** (p ≈ 0,2).
- **Frente a LB-1:**
  - con las preguntas originales, solo la precisión es significativamente mejor (25/9/16, p = 0,030);
  - sin tildes, también Recall@5 (p = 0,038), el recall de artículos (p = 0,023) y la precisión (p < 0,001).

  La evidencia principal es la dirección consistente en techo, Recall@3, MRR, precisión y artículo de mayor rango, que se mantiene sin tildes (libros `logs/v2/Pruebas_Recall_Retrieve_LB2_C.xlsx` y `logs/v2_sin_tildes/Pruebas_Recall_Retrieve_LB2_C_sin_tildes.xlsx`).
- La norma de mayor rango baja una pregunta frente a LB-1 (0,96 → 0,92; pierde Q35 y Q44, gana Q43). La baja la produce la normalización (V1), no el encabezado.
- Q31–Q50 siguen en borrador y hay 9 mapeos manuales sin validar.
- El encabezado (mediana de 53 tokens) es tan largo como un fragmento típico. Funciona, pero un encabezado más corto podría rendir distinto; no se probó, porque los encabezados se fijaron antes de la evaluación.
- Se mide recuperación; falta la evaluación de punta a punta con el LLM.

## 6. Para adoptar LB-2 (pendiente de aprobación)

1. Fijar `LB2` en `src/query/baseline.py` con su prueba, y la configuración (`collection_name`, `vector_name`, `text_field`, `query_normalization`).
2. (Descartado) `snowballstemmer` no hace falta: LB-2 no usa stemming.
3. Armar el paquete de datos LB2 con la colección v2, subirlo como nueva revisión del dataset privado y reconstruir el Space con `RAG_COLLECTION`, `RAG_VECTOR_NAME`, `RAG_TEXT_FIELD` y `RAG_QUERY_NORMALIZATION`.
4. Integrar `mejoras-recuperacion` a `master` en los dos repos.

## Archivos

- `logs/v2/` (`Pruebas_Coleccion_v2.xlsx`, `resultados.jsonl`) y `logs/v2_sin_tildes/` (`Pruebas_Coleccion_v2_sin_tildes.xlsx`), fuera de git.
- Encabezados y manifiesto: `storage/outputs/collections/istae_chunks_e5_v2.headers.jsonl` y `.manifest.json`.
- Comando:
  ```powershell
  python .\scripts\eval_recall_retrieve.py run --variants C-sin-rerank,C-v2-V0,C-v2-V1,C-v2-V2,C-v2-V3,C-LB2,C-v2-V5,C-v2-V5L --out-dir logs\v2 [--sin-tildes]
  ```
