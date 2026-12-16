"""Parámetros de la línea base B/C en un solo lugar.

LB-1 (2026-11-06) se describe en la sección «Línea base B/C» del README y su
justificación en ``Justificacion_Linea_Base.md``; ``candidate_k`` = 20 está
ratificado por la Prueba 5 (``Resultados_Prueba5_Candidatos.md``).

Los usan los valores por defecto de ``scripts/query_rag.py`` y el servicio
``/retrieve``, que **no** los expone en el request. ``tests/test_baseline.py``
los fija: cambiarlos debe ser una decisión explícita (una nueva versión).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from query.hierarchy.catalog import RELATION_COMPATIBLE, RELATION_DEVELOPS


@dataclass(frozen=True)
class Baseline:
    id: str
    # Recuperación híbrida y reranking.
    top_k: int
    candidate_k: int
    prefetch_k: int
    rrf_k: int
    rerank_batch_size: int
    # Contexto por artículos (--expansion units).
    max_context_tokens: int
    max_unit_tokens: int
    # Capa jerárquica (arquitectura C).
    hierarchy_relations: tuple[str, ...]
    hierarchy_depth: int
    hierarchy_search: str
    hierarchy_candidate_k: int
    hierarchy_max_units: int
    hierarchy_max_per_document: int
    hierarchy_max_tokens: int
    hierarchy_min_score: float | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hierarchy_relations"] = list(self.hierarchy_relations)
        return data


LB1 = Baseline(
    id="LB-1",
    top_k=5,
    candidate_k=20,
    prefetch_k=20,
    rrf_k=60,
    rerank_batch_size=4,
    max_context_tokens=4000,
    max_unit_tokens=1500,
    hierarchy_relations=(RELATION_DEVELOPS, RELATION_COMPATIBLE),
    hierarchy_depth=2,
    hierarchy_search="joint",
    hierarchy_candidate_k=20,
    hierarchy_max_units=3,
    hierarchy_max_per_document=1,
    hierarchy_max_tokens=1500,
    hierarchy_min_score=None,
)

CURRENT_BASELINE = LB1

# LB-2 (2026-11-20): mismos parámetros que LB-1; cambia solo la representación de la búsqueda (colección v2:
# encabezado de contexto + normalización sin tildes). Ver Resultados_Prueba_Coleccion_v2.md.
LB2 = replace(LB1, id="LB-2")


@dataclass(frozen=True)
class Representation:
    """Cómo se busca en Qdrant: colección, vector, campo de texto y normalización de la consulta léxica."""

    collection_name: str
    vector_name: str | None
    text_field: str
    query_normalization: str

    def to_config(self) -> dict[str, Any]:
        """Claves de configuración que leen ``query.retrieval`` y la capa jerárquica."""
        return asdict(self)


@dataclass(frozen=True)
class Profile:
    """Línea base completa: parámetros de recuperación + representación. El servicio la elige por consulta."""

    id: str
    params: Baseline
    representation: Representation

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "params": self.params.to_dict(), "representation": self.representation.to_config()}


LB1_REPRESENTATION = Representation(collection_name="istae_chunks_e5_base", vector_name=None,
                                    text_field="text", query_normalization="none")
LB2_REPRESENTATION = Representation(collection_name="istae_chunks_e5_v2", vector_name="e5_ctx",
                                    text_field="text_ctx_fold", query_normalization="fold")

PROFILES: dict[str, Profile] = {
    "LB-1": Profile("LB-1", LB1, LB1_REPRESENTATION),
    "LB-2": Profile("LB-2", LB2, LB2_REPRESENTATION),
}
DEFAULT_PROFILE_ID = "LB-1"


def normalize_profile_id(value: str) -> str:
    """Acepta ``LB-2``, ``lb2`` o ``LB 2`` → ``LB-2``. Error si no es un perfil conocido."""
    key = "".join(ch for ch in value.upper() if ch.isalnum())
    for profile_id in PROFILES:
        if key == profile_id.replace("-", ""):
            return profile_id
    raise ValueError(f"Línea base desconocida {value!r}; use una de {list(PROFILES)}.")
