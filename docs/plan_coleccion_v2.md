# Plan: colección v2 (representación de fragmentos y consultas)

> **Nota (2026-12-03):** plan ya ejecutado; el resultado es LB-2. Las variantes V0 a V5L y el stemming ya no están en el código. Su versión, que no llegó a commitearse, está en `logs/v2/codigo_variantes_v2.zip` (fuera de git).

**Rama:** `mejoras-recuperacion` (`rag-istae-query` y `rag_istae_ingestion`) · **Fecha:** 2026-11-19 · **Estado:** propuesta, pendiente de aprobación antes de indexar.

## 1. Motivo

Las pruebas de parámetros ya no dan más:
- el rerank no aporta (`Resultados_Prueba_Rerank.md`);
- `prefetch_k` 50 no mejora (`Resultados_Prueba_Prefetch50.md`);
- `top_k` 8 tampoco (`Resultados_Prueba_TopK8.md`).

El límite es la **representación**. **No se vuelve a fragmentar:** se reutilizan los 9.623 fragmentos actuales y cambia solo cómo se representan en el índice. El 26 % de las fuentes esperadas no llega a los 20 candidatos (`Diagnostico_Fuentes_Perdidas.md`). La v2 ataca tres de las causas encontradas:

| Causa (diagnóstico o prueba) | Fuentes afectadas | Factor de la v2 |
|---|---|---|
| La pregunta nombra la norma, pero el fragmento no (p. ej. «Art. 54 del Reglamento de Régimen Académico» frente a «Artículo 54.-») | 3, y contribuye en otras | **Encabezado de contexto** |
| Estructura de EXT09: los indicadores ocupan 21–23 secciones y casi ninguna repite el nombre del indicador | 3 | **Encabezado de contexto** (con el indicador al que pertenece la sección) |
| Consultas sin tildes: BM25 pierde 0,22 de recall y el Recall@5 híbrido baja de 0,69 a 0,58 | Usuarios reales (no aparece en el Gold Standard, que está bien escrito) | **Normalización léxica** (sin tildes) |
| Variantes morfológicas («destituir» / «destitución») | Parte de los 7 casos de lenguaje coloquial | **Stemming** (opcional, factor aparte) |

No se espera que la v2 resuelva el lenguaje coloquial frente al normativo (7 casos, la causa más frecuente) ni las preguntas compuestas. Eso queda para la reformulación de consultas.

## 2. Restricción técnica verificada

El Qdrant **local**, en modo embebido (el que usamos en local y en el Space de Hugging Face), **solo admite índices de texto con la tokenización por defecto**. Lo comprobé con `qdrant-client` 1.20 en memoria: un índice con `ascii_folding` o `stemmer` se crea, pero la consulta falla con `NotImplementedError: Text queries in the local Qdrant only support text indexes with the default tokenization`.

**Solución, también verificada en memoria:** la aplicación normaliza el texto **antes** de indexarlo y la consulta **antes** de buscar, con la misma función, y el índice sigue con la tokenización por defecto. «titulacion», «titulación» y «Constitucion» encuentran el documento correcto, y la búsqueda híbrida con vector con nombre más campo de texto normalizado funciona en modo local. No hace falta un servidor Qdrant ni cambiar la arquitectura.

## 3. Diseño de la colección

Una sola colección nueva, **`istae_chunks_e5_v2`**, en el mismo `vector_store/qdrant`. La colección de LB-1 (`istae_chunks_e5_base`) **no se toca**: solo se lee para copiar sus vectores y su payload.

- **Mismos 9.623 puntos,** con los mismos IDs (`stable_point_id(chunk_id)`), los mismos `chunk_id` y el mismo payload de LB-1, incluido el campo `text` original. El LLM sigue recibiendo **artículos completos**: la búsqueda encuentra fragmentos, cada fragmento se sube a su artículo con `units.jsonl` y el texto del artículo sale de `units.jsonl`. Si el artículo supera los 1.500 tokens, solo se envían los fragmentos acertados ±1, y su texto se lee del campo `text` de Qdrant; por eso ese campo se conserva intacto. El encabezado solo se usa para buscar: nunca se agrega al texto que recibe el LLM. **No se vuelve a fragmentar:** `chunks.jsonl` y `units.jsonl` no cambian, así que los `unit_id` y el Gold Standard quedan intactos.
- **Dos vectores con nombre** (768 dimensiones, coseno, normalizados):

| Vector | Contenido | Origen |
|---|---|---|
| `e5` | `passage: <texto>` | **Copiado** de LB-1, sin recalcular: así el control es idéntico |
| `e5_ctx` | `passage: <encabezado> <texto>` | Calculado con el mismo E5 local |

- **Campos de texto con índice** (tokenización por defecto, minúsculas, `scoring`):

| Campo | Contenido |
|---|---|
| `text` | Texto original (igual que LB-1; control) |
| `text_fold` | `fold(texto)` |
| `text_ctx_fold` | `fold(encabezado + texto)` |
| `text_ctx_stem` | `stem(fold(encabezado + texto))`, solo si se aprueba el stemming |

- **`fold`:** minúsculas, sin tildes ni diéresis (NFD → quitar marcas → NFC) y **conservando la ñ**. Es la misma función en ingestión y en consulta. Como los repos no se importan entre sí, la función se duplica, y una prueba en cada repo fija los mismos casos.
- **`stem`:** Snowball para español (`snowballstemmer`, BSD, Python puro) sobre los tokens ya normalizados. Requiere agregar esa dependencia.

### 3.1 Encabezado de contexto

Se arma a partir de `units.jsonl` (unidad de cada fragmento) y del catálogo normativo (nombre y sigla de la norma). Sin LLM y de forma determinista. **No usa los `headings` de Docling:** en los 28 documentos DOCX (todas normas internas), el 65 % de los fragmentos no los tiene y el 100 % no tiene páginas. En cambio, las unidades sí tienen título en el 99,9 % de los artículos, en DOCX y en PDF. Ejemplos:

```text
[INT-PRAL] Reglamento de Prácticas Preprofesionales · CAPÍTULO V · Art. 22. Experiencia laboral
[EXT-RRA] Reglamento de Régimen Académico (RRA) · CAPÍTULO I VINCULACIÓN CON LA SOCIEDAD · Art. 43. Características y componentes de las prácticas preprofesionales…
[EXT-MEE24] Modelo de Evaluación Externa 2024 (CACES) · Indicador 4.1.8 Acompañamiento pedagógico a estudiantes · Evidencias
[EXT-LOES] Ley Orgánica de Educación Superior (LOES) · Disposición general Tercera
```

- **Norma:** el nombre del catálogo y la sigla corta (de `EXT-RRA` sale «RRA»). La sigla es la que usan los usuarios («LOES», «RRA», «CACES»).
- **Ubicación:** el capítulo o título (`path` de la unidad) y el artículo, la disposición o la sección (`label` y `title`).
- **EXT09:** cada sección hereda el **indicador** al que pertenece. Se toma de la última sección anterior cuyo título tenga la forma `N.N.N. INDICADOR …`, porque títulos como «Descripción» o «Evidencias» no dicen de qué indicador son.
- **Datos medidos:**
  - todos los fragmentos tienen unidad y todos los documentos están en el catálogo;
  - la mediana es de **50 tokens por fragmento**, así que un encabezado de 20–35 tokens es una señal fuerte. Ese es el riesgo a vigilar: que todos los fragmentos de una norma se parezcan demasiado entre sí;
  - 175 fragmentos ya superan los 512 tokens de E5 y pierden su final; el encabezado les quita un poco más. Es un efecto pequeño, pero se reporta.

## 4. Cambios de código

| Repo | Archivo | Cambio |
|---|---|---|
| ingestión | `scripts/build_collection_v2.py` (nuevo) | Lee LB-1 (scroll con vectores y payload, solo lectura), `units.jsonl` y el catálogo; arma encabezados; calcula `e5_ctx`; crea `istae_chunks_e5_v2` con los vectores y campos de la sección 3. Si la colección ya existe, no la recrea sin `--recreate`. Escribe `outputs/v2_headers.jsonl` para revisar los encabezados. |
| ingestión | `ingestion/text_normalization.py` (nuevo) y su prueba | `fold` y `stem`. |
| consulta | `src/query/text_normalization.py` (nuevo) y su prueba | La misma función, con los mismos casos de prueba. |
| consulta | `src/query/retrieval.py` | `vector_search`, `bm25_search` e `hybrid_search` aceptan, por configuración, `vector_name` (ninguno = LB-1), `text_field` (`text` = LB-1) y `query_normalization` (`none`, `fold` o `fold_stem`). La capa jerárquica usa la misma búsqueda, así que hereda los cambios. |
| consulta | `src/query/config.py` y `config/local.example.json` | Claves nuevas, con valores por defecto idénticos a LB-1. |
| consulta | `scripts/eval_recall_retrieve.py` | Variantes con cambios de **configuración** (colección, vector, campo y normalización), además de los parámetros; opción `--sin-tildes`, que corre las preguntas sin tildes, conservando la ñ. |
| consulta | `scripts/diagnose_missed_sources.py` | Acepta los mismos cambios, para ver qué causas resuelve cada variante. |

El servicio `/retrieve` y el Space **no cambian** en esta fase. Solo se tocan si la v2 se adopta (sección 7).

## 5. Variantes y criterio (un factor a la vez)

Todas en la **arquitectura C**, sin rerank (la configuración publicada). Desde el 2026-11-19 las pruebas de mejora se hacen **solo con C**, la arquitectura integrada en la app; B ya no se evalúa. Se mide con las 50 preguntas, con su texto original y **sin tildes**.

| Variante | Vector | Campo de texto | Consulta | Compara con | Pregunta que responde |
|---|---|---|---|---|---|
| **V0 control** | `e5` | `text` | sin cambios | LB-1 | ¿La colección nueva reproduce LB-1 exactamente? (Si no, se detiene.) |
| **V1 normalización** | `e5` | `text_fold` | `fold` | V0 | ¿Normalizar tildes conserva el resultado original y recupera el resultado sin tildes? |
| **V2 encabezado denso** | `e5_ctx` | `text_fold` | `fold` | V1 | ¿El encabezado ayuda en la parte semántica? |
| **V3 encabezado léxico** | `e5` | `text_ctx_fold` | `fold` | V1 | ¿El encabezado ayuda en la parte léxica? |
| **LB-2 encabezado completo** (adoptada) | `e5_ctx` | `text_ctx_fold` | `fold` | V1 | ¿El encabezado ayuda en las dos partes juntas? |
| **V5 stemming** (opcional) | la mejor de V2, V3 y LB-2 | `text_ctx_stem` | `fold_stem` | la mejor de V2, V3 y LB-2 | ¿El stemming suma algo a lo anterior? |

**Métricas:** las mismas de la prueba de reranking: techo Recall@20, Recall@1/3/5, MRR, recall y precisión del contexto, norma y artículo de mayor rango en C, tokens y tiempo. Se agrega:
- **robustez:** la diferencia entre el texto original y el texto sin tildes;
- **diagnóstico:** cuántas de las 21 fuentes perdidas entran a los candidatos.

**Criterio, fijado de antemano:**
- V1 se adopta si **no empeora** con las preguntas originales y **mejora** sin tildes.
- Un encabezado (V2, V3 o LB-2) se adopta si sube el techo o Recall@3 de forma consistente (más victorias que derrotas en la comparación pareada) **sin bajar** la norma de mayor rango en C.
- El stemming se adopta solo si suma algo después de lo anterior.

**Para no sobreajustar:**
- se reportan por separado Q01–Q30 (validadas) y Q31–Q50 (borrador);
- los encabezados se fijan **antes** de mirar los resultados y no se ajustan pregunta por pregunta.

## 6. Ejecución y seguridad de los datos

1. Respaldar `storage/vector_store/qdrant` (84 MB) en `storage/backups/qdrant_<fecha>/`. Los modelos, el corpus y las salidas no cambian.
2. Comprobar que no haya otro proceso usando Qdrant (servicio `/retrieve` local, scripts de consulta).
3. Construir `istae_chunks_e5_v2`. Hay que calcular 9.623 vectores `e5_ctx` en CPU; los de `e5` se copian.
4. Verificar:
   - LB-1 sigue intacta (9.623 puntos y una muestra de vectores idénticos);
   - la v2 tiene 9.623 puntos y los mismos IDs;
   - el `units_sha256` no cambió;
   - V0 reproduce las métricas de LB-1.
5. Ejecutar V1 → V5 y documentar los resultados en `Resultados_Prueba_Coleccion_v2.md`.

**Antes del paso 3 te pido confirmación,** como dice la regla del proyecto.

## 7. Si la v2 se adopta (fase posterior, no incluida aquí)

- Paquete de datos **LB2** (`build_data_bundle.py` con la colección nueva) y nueva revisión del dataset privado en Hugging Face, que subes tú.
- Variables del servicio, por ejemplo `RAG_VECTOR_NAME`, `RAG_TEXT_FIELD` y `RAG_QUERY_NORMALIZATION`, en el `Dockerfile`, y una nueva carpeta del Space con `prepare_space.py`.
- `/health` informa la colección y la línea base nueva.
- Integración a `master` solo con tu aprobación.

## 8. Decisiones abiertas

1. **Stemming:** ¿se incluye V5 (agrega la dependencia `snowballstemmer`) o se deja para después?
2. **Composición del encabezado:** norma (nombre y sigla), ubicación (capítulo o título) y artículo o indicador. ¿Agregarías algo, por ejemplo el emisor o el rango?
