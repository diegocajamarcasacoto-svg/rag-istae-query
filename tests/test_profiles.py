"""Perfiles de línea base (LB-1 y LB-2): definición, disponibilidad y elección por consulta en el motor.

Usa Qdrant en memoria; no carga modelos ni conecta a storage/.
"""

import unittest
from unittest import mock

from qdrant_client import QdrantClient, models

from query.baseline import (DEFAULT_PROFILE_ID, LB1, LB1_REPRESENTATION, LB2, LB2_REPRESENTATION, PROFILES,
                            normalize_profile_id)
from query.engine import RetrievalEngine, profile_unavailable_reason


class ProfileDefinitionTests(unittest.TestCase):
    def test_profiles(self) -> None:
        self.assertEqual(DEFAULT_PROFILE_ID, "LB-1")
        self.assertEqual(list(PROFILES), ["LB-1", "LB-2"])
        self.assertEqual(PROFILES["LB-1"].params, LB1)
        # LB-2 = mismos parámetros que LB-1; solo cambia la representación.
        self.assertEqual({**LB2.to_dict(), "id": "LB-1"}, LB1.to_dict())
        self.assertEqual(LB1_REPRESENTATION.to_config(), {"collection_name": "istae_chunks_e5_base", "vector_name": None,
                                                          "text_field": "text", "query_normalization": "none"})
        self.assertEqual(LB2_REPRESENTATION.to_config(), {"collection_name": "istae_chunks_e5_v2", "vector_name": "e5_ctx",
                                                          "text_field": "text_ctx_fold", "query_normalization": "fold"})

    def test_normalize_profile_id(self) -> None:
        for value in ("LB-2", "lb2", "LB 2", " lb-2 "):
            self.assertEqual(normalize_profile_id(value), "LB-2")
        with self.assertRaises(ValueError):
            normalize_profile_id("LB-3")


class AvailabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = QdrantClient(":memory:")
        self.client.create_collection("istae_chunks_e5_base", vectors_config=models.VectorParams(
            size=2, distance=models.Distance.COSINE))

    def test_lb1_available_lb2_missing_collection(self) -> None:
        self.assertEqual(profile_unavailable_reason(self.client, PROFILES["LB-1"]), "")
        self.assertIn("no existe la colección", profile_unavailable_reason(self.client, PROFILES["LB-2"]))

    def test_lb2_needs_its_named_vector(self) -> None:
        self.client.create_collection("istae_chunks_e5_v2", vectors_config={
            "e5": models.VectorParams(size=2, distance=models.Distance.COSINE)})
        self.assertIn("no tiene el vector e5_ctx", profile_unavailable_reason(self.client, PROFILES["LB-2"]))
        self.client.delete_collection("istae_chunks_e5_v2")
        self.client.create_collection("istae_chunks_e5_v2", vectors_config={
            "e5": models.VectorParams(size=2, distance=models.Distance.COSINE),
            "e5_ctx": models.VectorParams(size=2, distance=models.Distance.COSINE)})
        self.assertEqual(profile_unavailable_reason(self.client, PROFILES["LB-2"]), "")


class EngineProfileTests(unittest.TestCase):
    def _engine(self, status=None):
        catalog = mock.Mock(documents={})
        index = mock.MagicMock(document_ids=frozenset())
        index.__len__.return_value = 0
        return RetrievalEngine(config={"collection_name": "istae_chunks_e5_base", "otra": 1}, e5=None, reranker=None,
                               client=mock.Mock(), unit_index=index, catalog=catalog,
                               index_version={"collection": "x", "units_sha256": "u", "catalog_sha256": "k"},
                               profile_status=status)

    def test_retrieve_uses_profile_params_and_representation(self) -> None:
        engine = self._engine()
        captured = {}

        def fake_pipeline(question, **kwargs):
            captured.update(kwargs)
            raise RuntimeError("fin")

        with mock.patch("query.engine.run_units_pipeline", side_effect=fake_pipeline):
            with self.assertRaises(RuntimeError):
                engine.retrieve("q", rerank=False, hierarchy=True, profile="LB-2")
        self.assertEqual(captured["params"], LB2)
        self.assertEqual(captured["config"]["vector_name"], "e5_ctx")
        self.assertEqual(captured["config"]["collection_name"], "istae_chunks_e5_v2")
        self.assertEqual(captured["config"]["otra"], 1)  # el resto de la configuración se conserva

        with mock.patch("query.engine.run_units_pipeline", side_effect=fake_pipeline):
            with self.assertRaises(RuntimeError):
                engine.retrieve("q", rerank=False, hierarchy=True)  # sin perfil: config y params del motor
        self.assertEqual(captured["params"], LB1)
        self.assertNotIn("vector_name", captured["config"])

    def test_unavailable_profile_is_rejected(self) -> None:
        engine = self._engine(status={"LB-1": "", "LB-2": "no existe la colección istae_chunks_e5_v2"})
        with self.assertRaisesRegex(ValueError, "no está disponible"):
            engine.retrieve("q", profile="LB-2")
        info = engine.info()
        self.assertFalse(info["baselines"]["LB-2"]["available"])
        self.assertTrue(info["baselines"]["LB-1"]["available"])
        self.assertEqual(engine.index_version_for("LB-2")["collection"], "istae_chunks_e5_v2")
        self.assertEqual(engine.index_version_for("LB-2")["units_sha256"], "u")


if __name__ == "__main__":
    unittest.main()
