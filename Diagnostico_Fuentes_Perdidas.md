# Diagnóstico de las fuentes que no llegan a los 20 candidatos

> **Nota (2026-12-03):** `diagnose_missed_sources.py` ya no está en el repositorio. Los scripts eliminados en la limpieza se pueden recuperar del historial de git (commit `3c49fbf`).

**Fecha:** 2026-11-14 · **Rama:** `mejoras-recuperacion` · **Línea base:** LB-1 (búsqueda híbrida E5 + BM25, `prefetch_k` = `candidate_k` = 20, RRF k = 60) · **Gold Standard:** v4, 50 preguntas, 81 fuentes esperadas (Fuente 1 y Fuente 2).

**Resultado:** 21 de las 81 fuentes (26 %) no aparecen entre los 20 candidatos. Las 21 se reparten en tres grupos según *qué tan lejos* quedan (5, 8 y 8) y en seis causas según *por qué* quedan fuera. 13 de las 21 están cerca del corte; las otras 8 requieren cambiar la representación del texto o de la pregunta.

El 26 % se cuenta por fuente. El techo Recall@20 = 0,78 de la evaluación anterior es un promedio por pregunta (macropromedio), y por eso las cifras no coinciden exactamente.

Script: `scripts/diagnose_missed_sources.py` (solo lectura). Detalle por caso, con extractos: `logs/diagnostico_fuentes/diagnostico.md` y `diagnostico.json`.

## Método

Para cada fuente esperada se ejecutó la pregunta original y se registró:

- si algún artículo esperado está entre los 20 candidatos de LB-1;
- la posición de su mejor fragmento en la búsqueda vectorial, en BM25 y en la híbrida, buscando hasta 300 resultados;
- el vocabulario compartido entre la pregunta y el artículo, sin tildes ni palabras vacías;
- qué documentos ocupan el Top-5 en su lugar.

Luego cada caso se clasificó a mano leyendo la pregunta y el artículo.

Indicador general: las fuentes encontradas comparten en promedio el **41 %** de las palabras de la pregunta; las perdidas, el **29 %**.

## 1. Qué tan lejos quedan

| Grupo | Fuentes | Casos | Qué significa |
|---|---|---|---|
| **A. Justo después del corte** | 5 | Q08 F2, Q36 F1, Q45 F1, Q46 F1, Q46 F2 | Con una búsqueda más profunda, el híbrido las ubica entre las posiciones 10 y 15. Quedan fuera porque cada buscador las pone entre la 14 y la 29, y con `prefetch_k` = 20 una de las dos listas las corta. |
| **B. En una sola de las listas, cerca** | 8 | Q06 F2, Q15 F2, Q29 F2, Q30 F1, Q35 F1, Q40 F2, Q44 F2, Q48 F1 | Un buscador las ubica entre la 18 y la 40, el otro mucho más abajo. RRF favorece lo que aparece en ambas listas, así que quedan relegadas. |
| **C. Lejos en ambas** | 8 | Q03 F2, Q23 F1, Q30 F2, Q31 F2, Q36 F2, Q43 F1, Q43 F2, Q49 F1 | Más allá de la posición 50, o ausentes, en los dos buscadores. Ningún ajuste de profundidad las recupera. |

## 2. Por qué quedan fuera (causa principal, leída caso a caso)

| Causa | Fuentes | Casos | Ejemplo |
|---|---|---|---|
| **Lenguaje coloquial frente a lenguaje normativo** | 7 | Q03 F2, Q06 F2, Q15 F2, Q43 F1, Q43 F2, Q44 F2, Q49 F1 | Q43: «me encontraron usando el celular en un examen» frente a «fraude o deshonestidad académica» (RRA art. 38). Q15: «repruebo por tercera vez» frente a «matricularse hasta por tercera ocasión» (LOES art. 84). Q49: «destituir» frente a «destitución». |
| **La pregunta nombra la norma, pero el fragmento no** | 3 | Q31 F2, Q36 F2, Q40 F2 | Q40 cita «Art. 54 del Reglamento de Régimen Académico», pero el fragmento dice «Artículo 54.-» y no menciona el reglamento. Las preguntas del tipo «¿en qué artículo de [norma] se basa?» no tienen con qué coincidir. |
| **Estructura de EXT09 (tablas e indicadores largos)** | 3 | Q23 F1, Q30 F1, Q48 F1 | La tabla de Q23 se extrajo como «Organización, Subcriterios = 2. …». Los indicadores 3.2.3 y 4.1.8 ocupan 21–23 fragmentos, y la mayoría no repite el nombre del indicador. En Q48 la pregunta además nombra el indicador «4.1.8». |
| **Respuesta en un literal de un artículo largo** | 2 | Q35 F1, Q45 F1 | Q35: la escala de calificación está en el literal c) del art. 67 del RRA, que trata varios aspectos del sistema de evaluación. Q45: el art. 207 de la LOES ocupa 17 fragmentos. |
| **Pregunta compuesta: la otra norma domina la búsqueda** | 2 | Q29 F2, Q30 F2 | «¿Qué exige el CACES… y cómo lo cumple el ISTAE?»: los candidatos se llenan con la norma más afín a la primera parte (EXT09, INT02) y la norma interna queda abajo. |
| **Cercanía al corte, sin otra causa clara** | 4 | Q08 F2, Q36 F1, Q46 F1, Q46 F2 | Vocabulario compartido del 33–50 %; solo les falta profundidad. |

Cada fuente se asigna a una sola causa principal (total: 21). Q36 F2 también es un literal de un artículo largo (literal k del art. 27 del Estatuto).

## 3. Problemas del Gold Standard detectados (a validar)

- **Q31 F2:** espera EXT02 arts. 26 y 31 para «horas de la unidad de integración curricular». En el corpus, el art. 26 trata los requisitos y opciones de titulación y el art. 31 la investigación formativa; ninguno trata la carga horaria de la UIC. La numeración puede corresponder a otra versión del RRA. Q31 está en borrador.
- **Q46 F2:** el mapeo manual incluye `INT20-art40` (Seguimiento del convenio de devengación), que no trata el régimen disciplinario; las unidades pertinentes son `INT20-art40-2`, `art41` a `art43` y `art48`. No cambia el resultado (ninguna llega), pero conviene corregirlo.
- **Q03 F2:** el art. 75 del Reglamento de Titulación (cambio de opción de titulación) responde la segunda parte de la pregunta («qué pasa si no lo logro») de forma indirecta; no comparte ninguna palabra con ella. Revisar si es la fuente adecuada.

## 4. Qué implica para las mejoras

| Mejora | Grupos o causas que ataca | Fuentes que podría recuperar | Costo |
|---|---|---|---|
| **Ampliar `prefetch_k` (20 → 50) manteniendo 20 candidatos** | A y parte de B | Hasta 5 seguras y algunas de las 8 de B | Sin reindexar; minutos. La Prueba 5 cambió `prefetch_k` y `candidate_k` juntos y con rerank; esta variante es distinta (solo la profundidad de cada lista, sin rerank). |
| **Encabezado de contexto en cada fragmento** (norma, sigla, título, artículo o indicador) | «La pregunta nombra la norma», estructura de EXT09, «Art.» frente a «Artículo» | Hasta 6 | Colección nueva (v2). |
| **Índice sin tildes y con stemming** | Parte del lenguaje coloquial (p. ej. Q49, «destituir»/«destitución») | Pocas en el Gold Standard; protege a los usuarios que escriben sin tildes | Colección nueva (v2), mismo paso que el anterior. |
| **Reformular la consulta** (lenguaje coloquial → normativo, con LLM) o **seguir citas explícitas** en la capa jerárquica | Lenguaje coloquial (7, la causa más frecuente) y preguntas compuestas (2) | Incierto | LLM por consulta, o desarrollo en la capa jerárquica. |
| **Corregir el Gold Standard** | Q31, Q46, Q03 | Cambia el denominador, no la búsqueda | Validación manual. |

**Orden sugerido:** (1) `prefetch_k` 50, porque es barato y ataca un tercio de los casos; (2) colección v2 con encabezados de contexto y, como factores separados, índice sin tildes y con stemming; (3) la causa más frecuente (lenguaje coloquial) con reformulación o citas explícitas, que es la de mayor costo e incertidumbre.

## Limitaciones

- La clasificación por causa es manual y la hizo una sola persona; los casos dudosos se marcan.
- La heurística automática «el artículo nombra su norma» del script es aproximada (detecta también menciones a *otras* normas); no se usó para clasificar.
- Q31–Q50 están en borrador.
