"""Pruebas del servicio /retrieve (FastAPI TestClient con un motor falso, sin modelos ni Qdrant)."""

import csv
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from query.baseline import LB1, LB2, PROFILES
from query.engine import RetrievalOutput
from query.service.app import create_app
from query.service.settings import ServiceSettings, load_settings

KEY = "clave-de-prueba-secreta"
HEADERS = {"X-API-Key": KEY}


class FakeEngine:
    params = LB1
    profiles = PROFILES
    index_version = {"collection": "c", "units_sha256": "u", "catalog_sha256": "k"}
    load_timings = {"e5_load": 1.0}
    document_ids = frozenset({"INT08", "EXT02"})

    def __init__(self, fail: bool = False, unavailable: dict | None = None) -> None:
        self.calls = []
        self.profiles_used = []
        self.fail = fail
        self.unavailable = unavailable or {}

    def profile_reason(self, profile_id):
        return self.unavailable.get(profile_id, "")

    def index_version_for(self, profile_id):
        rep = PROFILES[profile_id].representation
        return {"collection": rep.collection_name, "vector_name": rep.vector_name or "", "text_field": rep.text_field,
                "query_normalization": rep.query_normalization, "units_sha256": "u", "catalog_sha256": "k"}

    def info(self):
        return {"baseline": "LB-1", "default_baseline": "LB-1", "units": 2, "documents": 2,
                "baselines": {pid: {"available": not self.profile_reason(pid)} for pid in PROFILES},
                "index_version": self.index_version_for("LB-1")}

    def retrieve(self, question, *, rerank=True, hierarchy=False, document_ids=None, profile=None):
        self.calls.append((question, rerank, hierarchy, document_ids))
        self.profiles_used.append(profile)
        if self.fail:
            raise RuntimeError("Qdrant no responde")
        units = [{"unit_id": "INT08-art12", "document_id": "INT08", "document_name": "Titulación", "rank": 6,
                  "label": "Art. 12", "title": "", "text": "Artículo 12.", "partial": False, "score": 0.9,
                  "origin": "base", "matched_chunk_ids": ["INT08:00039"]}]
        if hierarchy:
            units.append({**units[0], "unit_id": "EXT02-art43", "document_id": "EXT02", "rank": 3,
                          "origin": "hierarchy", "matched_chunk_ids": ["EXT02:00100"]})
        return RetrievalOutput(
            units=units, context="=== [INT08] Titulación ===\n[INT08-art12] Artículo 12.",
            tokens_estimated=12, warnings=[], timings={"query_embedding": 0.1, "reranking": 0.2},
            debug={"candidates": [{"chunk_id": "INT08:00039", "rrf_score": 0.03}]},
        )


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log_dir = Path(self.tmp.name)
        self.engine = FakeEngine()
        self.client = self._client(self.engine)

    def _client(self, engine, **settings):
        values = dict(retrieval_config={}, api_key=KEY, auth_disabled=False, log_dir=self.log_dir, cache_size=8)
        values.update(settings)

        def factory(_settings):
            if isinstance(engine, Exception):
                raise engine
            return engine

        client = TestClient(create_app(ServiceSettings(**values), engine_factory=factory))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def _post(self, **body):
        return self.client.post("/retrieve", json={"question": "¿Qué requisitos hay para egresar?", **body},
                                headers=HEADERS)

    def test_health_without_secrets(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["baseline"], "LB-1")
        self.assertNotIn(KEY, response.text)

    def test_requires_api_key(self) -> None:
        self.assertEqual(self.client.post("/retrieve", json={"question": "q"}).status_code, 401)
        self.assertEqual(self.client.post("/retrieve", json={"question": "q"},
                                          headers={"X-API-Key": "otra"}).status_code, 401)

    def test_auth_can_be_disabled_for_local_tests(self) -> None:
        client = self._client(FakeEngine(), api_key=None, auth_disabled=True)
        self.assertEqual(client.post("/retrieve", json={"question": "q"}).status_code, 200)

    def test_contract_for_b_and_c(self) -> None:
        b = self._post().json()
        self.assertEqual(b["contract_version"], "1.1")
        self.assertEqual(b["baseline"], "LB-1")
        self.assertEqual(b["index_version"]["collection"], "istae_chunks_e5_base")
        self.assertEqual(self.engine.profiles_used[-1], "LB-1")  # sin «baseline»: LB-1, como en 1.0
        self.assertEqual(b["mode"], {"rerank": False, "hierarchy": False, "architecture": "B"})
        self.assertEqual(b["units"][0]["unit_id"], "INT08-art12")
        self.assertIn("[INT08-art12]", b["context"])
        self.assertFalse(b["cached"])
        self.assertNotIn("debug", b)
        self.assertEqual(self.engine.calls[-1][1:3], (False, False))  # sin rerank por defecto
        c = self._post(hierarchy=True, rerank=True).json()  # el request todavía puede pedirlo
        self.assertEqual(c["mode"]["architecture"], "C")
        self.assertTrue(c["mode"]["rerank"])
        self.assertEqual(c["units"][-1]["origin"], "hierarchy")
        self.assertEqual(self.engine.calls[-1][1:3], (True, True))

    def test_baseline_lb2_is_selectable(self) -> None:
        r = self._post(hierarchy=True, baseline="LB-2").json()
        self.assertEqual(r["baseline"], "LB-2")
        self.assertEqual(self.engine.profiles_used[-1], "LB-2")
        self.assertEqual(r["index_version"]["collection"], "istae_chunks_e5_v2")
        self.assertEqual(r["index_version"]["vector_name"], "e5_ctx")
        self.assertEqual(r["index_version"]["query_normalization"], "fold")
        self.assertEqual(self._post(baseline="lb2").json()["baseline"], "LB-2")  # se normaliza el nombre

    def test_baseline_has_its_own_cache_entry(self) -> None:
        self._post(hierarchy=True)
        self._post(hierarchy=True, baseline="LB-2")
        self._post(hierarchy=True, baseline="LB-1")
        self.assertEqual(self.engine.profiles_used, ["LB-1", "LB-2"])

    def test_unknown_or_unavailable_baseline(self) -> None:
        self.assertEqual(self._post(baseline="LB-9").status_code, 422)
        client = self._client(FakeEngine(unavailable={"LB-2": "no existe la colección istae_chunks_e5_v2"}))
        response = client.post("/retrieve", json={"question": "q", "baseline": "LB-2"}, headers=HEADERS)
        self.assertEqual(response.status_code, 422)
        self.assertIn("no está disponible", response.json()["detail"])
        self.assertEqual(client.post("/retrieve", json={"question": "q"}, headers=HEADERS).status_code, 200)

    def test_health_lists_baselines(self) -> None:
        body = self.client.get("/health").json()
        self.assertEqual(body["default_baseline"], "LB-1")
        self.assertEqual(set(body["baselines"]), {"LB-1", "LB-2"})

    def test_debug_shows_profile_representation(self) -> None:
        debug = self._post(debug=True, baseline="LB-2").json()["debug"]
        self.assertEqual(debug["baseline_params"]["id"], "LB-2")
        self.assertEqual(debug["representation"]["text_field"], "text_ctx_fold")
        self.assertEqual(LB2.top_k, LB1.top_k)  # LB-2 solo cambia la representación

    def test_follow_up_turns_reuse_cached_context(self) -> None:
        first = self._post(turn=1).json()
        second = self._post(turn=2, question_id="Q27").json()
        self.assertTrue(second["cached"])
        self.assertEqual(second["units"], first["units"])
        self.assertNotEqual(second["run_id"], first["run_id"])
        self.assertEqual(len(self.engine.calls), 1)
        self._post(hierarchy=True)  # otro modo: otra entrada del caché
        self.assertEqual(len(self.engine.calls), 2)

    def test_question_whitespace_is_normalized(self) -> None:
        self._post()
        self.client.post("/retrieve", json={"question": "  ¿Qué requisitos   hay para egresar?  "}, headers=HEADERS)
        self.assertEqual(len(self.engine.calls), 1)

    def test_validation_errors(self) -> None:
        cases = [
            {"question": "   "},
            {"question": "q", "document_ids": ["INT99"]},
            {"question": "q", "document_ids": []},
            {"question": "q", "top_k": 10},
            {"question": "q", "history": [{"role": "user", "content": "hola"}]},
            {"question": "q", "turn": 0},
        ]
        for body in cases:
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/retrieve", json=body, headers=HEADERS).status_code, 422)

    def test_document_ids_are_passed_to_engine(self) -> None:
        self._post(document_ids=["int08"])
        self.assertEqual(self.engine.calls[0][3], ["INT08"])

    def test_debug_details(self) -> None:
        debug = self._post(debug=True).json()["debug"]
        self.assertEqual(debug["candidates"][0]["chunk_id"], "INT08:00039")
        self.assertEqual(debug["timings_ms"]["execution"]["reranking"], 200)
        self.assertEqual(debug["baseline_params"]["candidate_k"], LB1.candidate_k)

    def test_runs_are_logged_without_secrets(self) -> None:
        self._post(question_id="Q27", tag="servicio", turn=1)
        self._post(question_id="Q27", tag="servicio", turn=2)
        with (self.log_dir / "runs_index.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter=";"))
        self.assertEqual([row["question_id"] for row in rows], ["Q27", "Q27"])
        self.assertEqual(rows[0]["expansion"], "units")
        for path in self.log_dir.rglob("*"):
            if path.is_file():
                self.assertNotIn(KEY, path.read_text(encoding="utf-8-sig"))

    def test_engine_error_returns_500_with_run_id(self) -> None:
        client = self._client(FakeEngine(fail=True))
        with self.assertLogs("query.service", "ERROR"):  # la traza esperada no se imprime en la consola
            response = client.post("/retrieve", json={"question": "q"}, headers=HEADERS)
        self.assertEqual(response.status_code, 500)
        self.assertIn("run_id", response.json()["detail"])
        self.assertNotIn("Qdrant no responde", response.text)

    def test_engine_load_failure_returns_503(self) -> None:
        with self.assertLogs("query.service", "ERROR"):  # la traza esperada no se imprime en la consola
            client = self._client(FileNotFoundError("units.jsonl"))
        self.assertEqual(client.get("/health").status_code, 503)
        self.assertEqual(client.post("/retrieve", json={"question": "q"}, headers=HEADERS).status_code, 503)


class SettingsTests(unittest.TestCase):
    OVERRIDES = {"RAG_QDRANT_PATH": "q", "RAG_E5_MODEL_PATH": "e5", "RAG_RERANKER_MODEL_PATH": "bge",
                 "RAG_UNITS_PATH": "units.jsonl", "RAG_CATALOG_PATH": "catalogo.json", "RAG_COLLECTION": "c"}

    def setUp(self) -> None:
        # Configuración base vacía: las pruebas no dependen del config/local.json del equipo.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        empty = self.tmp / "vacio.json"
        empty.write_text("{}", encoding="utf-8")
        self.ENV = {"RAG_CONFIG": str(empty), **self.OVERRIDES}

    def test_config_with_utf8_bom_is_accepted(self) -> None:
        # PowerShell 5.1 (Set-Content -Encoding utf8) guarda el JSON con BOM.
        config = self.tmp / "local.json"
        config.write_text('{"collection_name": "desde-json"}', encoding="utf-8-sig")
        settings = load_settings({**self.OVERRIDES, "RAG_COLLECTION": "", "RAG_CONFIG": str(config),
                                  "RAG_API_KEY": KEY})
        self.assertEqual(settings.retrieval_config["collection_name"], "desde-json")

    def test_requires_api_key_unless_disabled(self) -> None:
        with self.assertRaises(ValueError):
            load_settings(dict(self.ENV))
        settings = load_settings({**self.ENV, "RAG_AUTH_DISABLED": "true"})
        self.assertTrue(settings.auth_disabled)

    def test_env_overrides_paths(self) -> None:
        settings = load_settings({**self.ENV, "RAG_API_KEY": KEY, "RAG_LOG_DIR": "-"})
        self.assertEqual(settings.retrieval_config["collection_name"], "c")
        self.assertTrue(settings.retrieval_config["units_path"].is_absolute())
        self.assertIsNone(settings.log_dir)
        self.assertNotIn(KEY, str(settings.describe()))

    def test_missing_config_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory) / "vacio.json"
            empty.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(KeyError, "units_path"):
                load_settings({"RAG_CONFIG": str(empty), "RAG_API_KEY": KEY})


if __name__ == "__main__":
    unittest.main()
