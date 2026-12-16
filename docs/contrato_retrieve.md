# Contrato del servicio `POST /retrieve` (versión 1.1)

Servicio de recuperación de `rag-istae-query` para las arquitecturas **B** (RAG híbrido) y **C** (RAG jerárquico) de `rag-istae-api`. Devuelve los artículos pertinentes y el contexto ya armado en el formato de la API. **No genera respuesta**: la API arma el prompt (`base_es` + `rag_es` [+ `jerarquia_es`] + `<documentos>`), llama al LLM con su propio modelo y verifica las citas.

- Código: `src/query/service/` (FastAPI), `src/query/engine.py` (motor residente), `src/query/pipeline.py` (mismo pipeline que `scripts/query_rag.py --expansion units`).
- Parámetros de recuperación: los de la línea base vigente (`src/query/baseline.py`, **LB-1**). No se pueden cambiar desde el request.

## Arranque

```powershell
cd rag-istae-query
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src;scripts"
$env:RAG_API_KEY = "<clave compartida con rag-istae-api>"
python .\scripts\serve_retrieval.py --host 127.0.0.1 --port 8100
```

Documentación interactiva: `http://127.0.0.1:8100/docs`. La carga inicial (E5, reranker, `units.jsonl`, catálogo y Qdrant) tarda unos 17 s y se hace una sola vez.

**Qdrant local admite un solo proceso.** Mientras el servicio está activo, no se pueden ejecutar los scripts de consulta (`query_rag.py`, `search_*.py`) sobre el mismo `vector_store/qdrant`. El servicio corre con un solo worker y atiende las consultas de a una.

### Variables de entorno

| Variable | Uso | Por defecto |
|---|---|---|
| `RAG_CONFIG` | JSON con el formato de `config/local.json` | `config/local.json` del repositorio |
| `RAG_QDRANT_PATH`, `RAG_E5_MODEL_PATH`, `RAG_RERANKER_MODEL_PATH`, `RAG_UNITS_PATH`, `RAG_CATALOG_PATH`, `RAG_COLLECTION` | Sobrescriben claves del JSON (contenedores u otro host) | — |
| `RAG_API_KEY` | Clave que los clientes envían en `X-API-Key` | **obligatoria** |
| `RAG_AUTH_DISABLED` | `true` desactiva la autenticación (solo pruebas locales) | `false` |
| `RAG_LOG_DIR` | Carpeta del registro de llamadas (`-` lo desactiva) | `logs/service` |
| `RAG_CACHE_SIZE` | Consultas en el caché LRU (`0` lo desactiva) | `128` |

## Líneas base (desde la versión 1.1)

El servicio carga **dos líneas base** y el request elige una con el campo `baseline`. **Si no se envía, se usa LB-1**, que responde exactamente igual que en la versión 1.0. Las dos comparten los modelos, `units.jsonl`, el catálogo y el cliente Qdrant; las define el código (`query.baseline.PROFILES`), no las variables de entorno.

| Línea base | Parámetros | Colección | Vector | Campo de texto (BM25) | Consulta léxica |
|---|---|---|---|---|---|
| `LB-1` (por defecto) | `top_k` 5, 20 candidatos, RRF k = 60, 4.000 tokens, capa jerárquica de LB-1 | `istae_chunks_e5_base` | sin nombre | `text` | sin normalizar |
| `LB-2` | **Los mismos que LB-1** | `istae_chunks_e5_v2` | `e5_ctx` (encabezado + fragmento) | `text_ctx_fold` (encabezado + fragmento, sin tildes) | sin tildes (`fold`) |

- **Lo que recibe el LLM es igual en las dos** (artículos completos, sin encabezado). LB-2 cambia solo cómo se buscan los fragmentos. Resultados: `Resultados_Prueba_Coleccion_v2.md`.
- **Disponibilidad:** al arrancar, el servicio comprueba que la colección y el vector de cada línea base existan en su Qdrant. Si falta la de LB-2 (por ejemplo, un paquete de datos que solo trae LB-1), `/health` la muestra como no disponible y un request con `"baseline": "LB-2"` responde 422. Si falta la de LB-1, el servicio no arranca.
- **Caché:** cada línea base tiene sus propias entradas.

## `GET /health`

Sin autenticación. Responde 200 con el estado, la línea base, el número de artículos y normas, la versión del índice y los tiempos de carga, o 503 si el motor no cargó. No incluye secretos ni rutas locales.

```json
{
  "status": "ok",
  "contract_version": "1.1",
  "baseline": "LB-1",
  "default_baseline": "LB-1",
  "baselines": {
    "LB-1": {"available": true, "reason": null, "collection_name": "istae_chunks_e5_base", "vector_name": null,
             "text_field": "text", "query_normalization": "none"},
    "LB-2": {"available": true, "reason": null, "collection_name": "istae_chunks_e5_v2", "vector_name": "e5_ctx",
             "text_field": "text_ctx_fold", "query_normalization": "fold"}
  },
  "units": 2748,
  "documents": 46,
  "index_version": {
    "collection": "istae_chunks_e5_base",
    "units_sha256": "2079998ac1e9aab5…",
    "catalog_sha256": "02c3a9b0c19c7ee7…"
  },
  "load_seconds": {"e5_load": 5.6, "reranker_load": 6.6, "units_load": 0.05, "catalog_load": 0.003, "qdrant_open": 4.7},
  "service": {"auth": "api_key", "cache_size": 128}
}
```

## `POST /retrieve`

Cabecera obligatoria: `X-API-Key: <RAG_API_KEY>`.

### Request

| Campo | Tipo | Por defecto | Descripción |
|---|---|---|---|
| `question` | string (1–2.000) | — | Consulta. **En una conversación, la API envía la primera pregunta del usuario** (ver «Conversación»). Los espacios repetidos se normalizan. |
| `rerank` | bool | `false` | Reordenar los candidatos con `bge-reranker-base`. Por defecto `false` desde el 2026-11-15: en la prueba de un factor (Gold Standard v4, 50 preguntas), sin rerank el resultado fue igual o mejor y unas 6 veces más rápido. Se puede pedir `true` por consulta. |
| `hierarchy` | bool | `false` | `false` = arquitectura **B**; `true` = **C** (agrega artículos de normas de rango superior relacionadas en el catálogo). |
| `baseline` | string | `"LB-1"` | Línea base: `"LB-1"` o `"LB-2"` (ver «Líneas base»). Acepta variantes como `"lb2"`. Un nombre desconocido o una línea base no disponible en el despliegue responde 422. LB-2 se evaluó solo en C. |
| `document_ids` | string[] | todo el corpus | Limita la búsqueda base a esas normas (p. ej. `["INT15"]`). La capa jerárquica puede agregar normas superiores fuera del filtro. |
| `turn` | int ≥ 1 | — | Solo para el registro: 1 = primera pregunta, > 1 = seguimiento. No afecta la búsqueda ni el caché. |
| `question_id`, `tag` | string | — | Solo para el registro (Gold Standard, experimento). |
| `debug` | bool | `false` | Incluye tiempos por etapa, candidatos, ranking y detalle de la jerarquía. |

Cualquier otro campo, como `top_k`, `candidate_k` o `history`, se rechaza con 422.

### Response (200)

| Campo | Descripción |
|---|---|
| `contract_version` | `"1.1"` |
| `run_id` | Identificador de la llamada en el registro (`logs/service/runs/<run_id>.json`). |
| `baseline` | Línea base aplicada (`"LB-1"` o `"LB-2"`). |
| `mode` | `{rerank, hierarchy, architecture: "B" \| "C"}` |
| `units[]` | Artículos en el orden en que se envían: primero los de la búsqueda base por relevancia, después los de la jerarquía. Campos: `unit_id` (mismo esquema de IDs que la API: `INT08-art12`), `document_id`, `document_name`, `rank` (1 = mayor jerarquía), `label`, `title`, `text` (texto del artículo; si es parcial, con `[…]` en los tramos omitidos), `partial`, `score` (del reranker; sin rerank, el de la fusión RRF), `origin` (`base` \| `hierarchy`) y `matched_chunk_ids`. |
| `context` | Bloque de documentos listo para `<documentos>…</documentos>`, en el formato de la API: `=== [DOC] Nombre ===` y `[unit_id] texto`. En C, como AJ: escala jerárquica, normas por rango con emisor, «incluida por jerarquía» y relaciones entre las normas presentes. |
| `tokens_estimated` | Tokens estimados de `context` (bytes UTF-8 / 4). |
| `warnings` | Avisos del pipeline, por ejemplo «sin normas superiores relacionadas». |
| `cached` | `true` si el resultado salió del caché. |
| `index_version` | Representación de la línea base aplicada (`collection`, `vector_name`, `text_field`, `query_normalization`) y sha256 de `units.jsonl` y del catálogo: identifican qué índice produjo la respuesta. |
| `timings_ms` | `{total}` de la llamada. |
| `debug` | Solo con `debug: true`: `candidates`, `ranked`, `excluded_units`, `hierarchy`, `document_order`, `timings_ms`, `baseline_params` y `representation`. |

### Errores

| Código | Cuándo |
|---|---|
| 401 | Falta `X-API-Key` o no es válida. |
| 422 | Pregunta vacía, `document_ids` vacío o desconocido, `turn` < 1, o un campo no admitido (`top_k`, `history`, …). |
| 503 | El motor no cargó (por ejemplo, falta `units.jsonl`). `/health` informa la causa. |
| 500 | Error interno. El detalle solo incluye el `run_id`; la causa queda en el registro. |
| 422 | `baseline` desconocido, o línea base no disponible en este despliegue (falta su colección o su vector). |

### Ejemplo real (Q27, arquitectura C, 2026-11-07)

```powershell
$body = @{ question = "Hice prácticas hace 7 años, ¿todavía me las pueden convalidar?"; hierarchy = $true; rerank = $true; question_id = "Q27"; turn = 1 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8100/retrieve -Headers @{ "X-API-Key" = $env:RAG_API_KEY } -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

Respuesta resumida (la medición original es de LB-1 con rerank; sin `rerank` en el request, el valor por defecto es `false`):

```json
{
  "contract_version": "1.0",
  "run_id": "20261107-225714_2423e4",
  "baseline": "LB-1",
  "mode": {"rerank": true, "hierarchy": true, "architecture": "C"},
  "units": [
    {"unit_id": "INT15-art22", "document_id": "INT15", "document_name": "Reglamento de Prácticas Preprofesionales",
     "rank": 6, "label": "Art. 22", "title": "Experiencia laboral", "text": "**Artículo 22. Experiencia laboral** . Las horas …",
     "partial": false, "score": 0.0292, "origin": "base", "matched_chunk_ids": ["INT15:…"]},
    {"unit_id": "INT15-art25", "origin": "base", "…": "…"},
    {"unit_id": "INT13-art50", "origin": "base", "…": "…"},
    {"unit_id": "EXT02-art43", "rank": 3, "origin": "base", "…": "…"},
    {"unit_id": "INT13-art48", "origin": "base", "…": "…"},
    {"unit_id": "EXT01-disp-general-cuarta-2", "rank": 2, "origin": "hierarchy", "…": "…"},
    {"unit_id": "EXT09-sec189", "rank": 4, "origin": "hierarchy", "…": "…"}
  ],
  "context": "=== ESCALA DE JERARQUÍA NORMATIVA (1 = mayor rango) ===\n1. Constitución\n…\n=== [EXT01] Ley Orgánica de Educación Superior (LOES) · Jerarquía 2: Ley orgánica · Emisor: Asamblea Nacional · incluida por jerarquía ===\n[EXT01-disp-general-cuarta-2] CUARTA.- …\n…\n=== RELACIONES ENTRE NORMAS ===\n- [INT15] Reglamento de Prácticas Preprofesionales — Debe ser compatible con → [EXT02] Reglamento de Régimen Académico\n…",
  "tokens_estimated": 3066,
  "warnings": [],
  "cached": false,
  "index_version": {"collection": "istae_chunks_e5_base", "units_sha256": "2079998a…", "catalog_sha256": "02c3a9b0…"},
  "timings_ms": {"total": 6795}
}
```

Tiempos medidos en CPU, en este equipo, para esa consulta:
- **B:** unos 3,2 s, de los cuales unos 2,6 s son del rerank.
- **C:** unos 6,8 s, porque se suma la capa jerárquica (unos 3,8 s).
- **Seguimiento con la misma pregunta:** 0 ms (`cached: true`).
- **B sin rerank:** unos 0,7 s.

Los artículos coinciden con los de `query_rag.py --no-generation` para la misma pregunta.

## Conversación (línea base: una conversación = un tema)

La primera pregunta del usuario define el contexto. Las preguntas de seguimiento se responden con **los mismos artículos**, sin recuperar de nuevo. Para otro tema, se abre otra conversación.

- `/retrieve` no recibe `history`: es una función pura pregunta → contexto.
- La arquitectura B/C de la API elige la consulta: el **primer mensaje del usuario** en `history`, o `question` si la conversación empieza. Como `rag-istae-web` envía todo el historial en cada turno, la primera pregunta siempre está disponible.
- Como la recuperación es determinista, cada turno obtiene el mismo contexto, y el caché del servicio evita recalcularlo.
- `turn` registra si la llamada corresponde al primer turno o a un seguimiento.
- El prompt `rag_es` indica que, si un seguimiento no puede responderse con esos artículos, el modelo use la frase de abstención y sugiera abrir una conversación nueva.

Limitaciones y evaluación prevista: ver la sección «Conversación» del README de `rag-istae-query`.

## Integración en `rag-istae-api` y `rag-istae-web`

La integración completa se describe en [`guia_integracion_api.md`](guia_integracion_api.md). B y C son independientes de A/AJ: la respuesta de `/retrieve` es la única fuente de artículos para la API:
- `context` va al LLM dentro de `<documentos>…</documentos>`;
- `units[].text` es contra lo que se verifican las citas (`parse_answer`), y una cita a un artículo que no se envió queda como desconocida;
- `units[]` (`label`, `title`, `text`, `partial`, `origin`) se agrega a las fuentes del evento `answer`, para que la web muestre el artículo sin `GET /units/{id}`.

La clase propuesta para la API está en [`integracion_api/rag.py`](integracion_api/rag.py).
