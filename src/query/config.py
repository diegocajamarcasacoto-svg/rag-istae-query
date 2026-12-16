from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REQUIRED = ("e5_model_path", "reranker_model_path", "qdrant_path", "collection_name")

# Representación en la colección (ver rag_istae_ingestion/config/collections/*.json). Los valores por defecto
# son los de LB-1: vector sin nombre, campo de texto «text» y consulta sin normalizar.
RETRIEVAL_DEFAULTS: dict[str, Any] = {
    "vector_name": None,
    "text_field": "text",
    "query_normalization": "none",
}


def apply_retrieval_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Completa las claves de representación sin pisar las que vienen en la configuración."""
    from query.text_normalization import MODES

    for key, value in RETRIEVAL_DEFAULTS.items():
        config.setdefault(key, value)
    if config["query_normalization"] not in MODES:
        raise ValueError(f"query_normalization debe ser uno de {MODES}: {config['query_normalization']!r}")
    return config


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8-sig"))  # acepta UTF-8 con o sin BOM
    missing = [key for key in REQUIRED if not config.get(key)]
    if missing:
        raise KeyError(f"Faltan claves de configuracion: {', '.join(missing)}")
    for key in ("e5_model_path", "reranker_model_path", "qdrant_path"):
        config[key] = Path(config[key]).expanduser().resolve()
    return apply_retrieval_defaults(config)
