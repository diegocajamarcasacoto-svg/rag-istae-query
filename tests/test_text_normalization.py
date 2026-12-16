"""Normalización léxica (query/text_normalization.py) y su uso en la búsqueda (query/retrieval.py).

Los NORMALIZATION_CASES son los mismos de rag_istae_ingestion: si la consulta y el índice no normalizan igual,
la búsqueda léxica no encuentra nada. Usa Qdrant en memoria; no conecta a storage/.

    python -m unittest discover -s tests -p "test_text_normalization.py" -v
"""

from __future__ import annotations

import unittest

from qdrant_client import QdrantClient, models

from query.config import RETRIEVAL_DEFAULTS, apply_retrieval_defaults
from query.retrieval import hybrid_search
from query.text_normalization import NORMALIZATION_CASES, fold, normalize

# Copia literal de rag_istae_ingestion/src/ingestion/text_normalization.py (contrato compartido).
EXPECTED_INGESTION_CASES = (
    ("none", "Titulación", "Titulación"),
    ("fold", "Titulación y MATRÍCULA", "titulacion y matricula"),
    ("fold", "Años, niño y pingüino", "años, niño y pinguino"),
    ("fold", "Constitucion", "constitucion"),
)


class NormalizationTests(unittest.TestCase):
    def test_shared_cases(self) -> None:
        self.assertEqual(NORMALIZATION_CASES, EXPECTED_INGESTION_CASES)
        for mode, text, expected in NORMALIZATION_CASES:
            with self.subTest(mode=mode, text=text):
                self.assertEqual(normalize(text, mode), expected)

    def test_fold_keeps_enye(self) -> None:
        self.assertEqual(fold("AÑO Pingüino Práctica"), "año pinguino practica")

    def test_defaults_are_lb1(self) -> None:
        self.assertEqual(RETRIEVAL_DEFAULTS, {"vector_name": None, "text_field": "text", "query_normalization": "none"})
        with self.assertRaises(ValueError):
            apply_retrieval_defaults({"query_normalization": "lemma"})


class RetrievalRepresentationTests(unittest.TestCase):
    """La búsqueda usa el vector con nombre, el campo de texto y la normalización de la configuración."""

    def setUp(self) -> None:
        self.client = QdrantClient(":memory:")
        self.client.create_collection("v2", vectors_config={
            "e5": models.VectorParams(size=2, distance=models.Distance.COSINE),
            "e5_ctx": models.VectorParams(size=2, distance=models.Distance.COSINE)})
        for name in ("text", "text_fold"):
            self.client.create_payload_index("v2", name, models.TextIndexParams(
                type=models.TextIndexType.TEXT, tokenizer=models.TokenizerType.WORD, lowercase=True, scoring=True))
        docs = ["La titulación requiere matrícula", "Evaluación docente"]
        self.client.upsert("v2", [models.PointStruct(
            id=i, vector={"e5": [1.0, 0.0] if i == 0 else [0.0, 1.0], "e5_ctx": [0.0, 1.0] if i == 0 else [1.0, 0.0]},
            payload={"chunk_id": f"D:{i}", "text": d, "text_fold": fold(d)}) for i, d in enumerate(docs)])
        self.lb1 = apply_retrieval_defaults({"collection_name": "v2", "vector_name": "e5"})
        self.v1 = apply_retrieval_defaults({"collection_name": "v2", "vector_name": "e5", "text_field": "text_fold",
                                            "query_normalization": "fold"})

    def _ids(self, config: dict, vector: list[float], text: str) -> set[int]:
        # prefetch_k=1: el mejor punto del vector y el mejor de la búsqueda léxica (si hay coincidencia).
        return {p.id for p in hybrid_search(self.client, config, vector, text, 1, 5, 60)}

    def test_accentless_query_needs_normalized_field(self) -> None:
        self.assertEqual(self._ids(self.lb1, [0.0, 1.0], "titulacion"), {1})
        self.assertEqual(self._ids(self.v1, [0.0, 1.0], "titulacion"), {0, 1})
        self.assertEqual(self._ids(self.v1, [0.0, 1.0], "TITULACIÓN"), {0, 1})

    def test_named_vector(self) -> None:
        ctx = {**self.v1, "vector_name": "e5_ctx"}
        self.assertEqual(self._ids(self.v1, [1.0, 0.0], "inexistente"), {0})
        self.assertEqual(self._ids(ctx, [1.0, 0.0], "inexistente"), {1})

    def test_hybrid_uses_both(self) -> None:
        hits = hybrid_search(self.client, self.v1, [0.0, 1.0], "titulacion", 5, 5, 60)
        self.assertEqual({p.id for p in hits}, {0, 1})


if __name__ == "__main__":
    unittest.main()
