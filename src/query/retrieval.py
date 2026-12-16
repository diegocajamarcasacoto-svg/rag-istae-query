from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from query.text_normalization import normalize


def load_e5(config: dict[str, Any]) -> SentenceTransformer:
    path = config["e5_model_path"]
    if not path.is_dir() or not any(path.iterdir()):
        raise FileNotFoundError(f"No existe el modelo E5 local: {path}")
    model = SentenceTransformer(str(path), device="cpu")
    model.max_seq_length = int(config.get("max_seq_length", 512))
    return model


def encode_query(model: SentenceTransformer, text: str, config: dict[str, Any]) -> list[float]:
    return model.encode(
        "query: " + text.strip(),
        convert_to_numpy=True,
        normalize_embeddings=bool(config.get("normalize_embeddings", True)),
    ).tolist()


def open_client(config: dict[str, Any]) -> QdrantClient:
    path = config["qdrant_path"]
    if not path.exists():
        raise FileNotFoundError(f"No existe la ruta Qdrant: {path}")
    client = QdrantClient(path=str(path))
    if not client.collection_exists(config["collection_name"]):
        client.close()
        raise RuntimeError(f"No existe la coleccion Qdrant: {config['collection_name']}")
    return client


def _vector_name(config: dict[str, Any]) -> str | None:
    """Vector con nombre de la colección (``e5``, ``e5_ctx``) o ``None`` para el vector sin nombre de LB-1."""
    return config.get("vector_name") or None


def _text_query(config: dict[str, Any], text: str) -> tuple[models.TextQuery, str]:
    """Consulta léxica sobre el campo configurado, normalizada igual que ese campo al indexarse.

    El Qdrant local solo admite índices de texto con tokenización por defecto: la normalización (sin
    tildes) la hace la aplicación con ``query.text_normalization``, la misma función que ingestión.
    """
    mode = config.get("query_normalization") or "none"
    return models.TextQuery(text=normalize(text, mode)), config.get("text_field") or "text"


def document_filter(document_ids: Sequence[str] | None) -> models.Filter | None:
    """Filtro de solo lectura por ``document_id``; ``None`` si no se restringe."""
    if not document_ids:
        return None
    return models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=list(document_ids)))])


def hybrid_search(
    client: QdrantClient,
    config: dict[str, Any],
    vector: list[float],
    text: str,
    prefetch_k: int,
    candidate_k: int,
    rrf_k: int,
    document_ids: Sequence[str] | None = None,
):
    """Vector + BM25 fusionados con RRF; ``document_ids`` restringe ambas búsquedas."""
    query_filter = document_filter(document_ids)
    text_query, text_field = _text_query(config, text)
    return client.query_points(
        collection_name=config["collection_name"],
        prefetch=[
            models.Prefetch(query=vector, using=_vector_name(config), limit=prefetch_k, filter=query_filter),
            models.Prefetch(query=text_query, using=text_field, limit=prefetch_k, filter=query_filter),
        ],
        query=models.RrfQuery(rrf=models.Rrf(k=rrf_k)),
        query_filter=query_filter,
        limit=candidate_k,
        with_payload=True,
    ).points
