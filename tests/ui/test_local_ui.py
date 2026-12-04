"""Run the optional pinned Gradio server against synthetic lifecycle scenarios."""

import contextlib
import importlib.util
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from rag_chatbot.grounded.pipeline import GroundedQA
from rag_chatbot.grounded.service import AnswerService, RETRIEVAL_CONFIG
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.ui.security import configure_environment
from rag_chatbot.ui.server import create_app
from rag_chatbot.ui.settings import UISettings

ROOT = Path(__file__).resolve().parents[2]


def read_helper(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = read_helper("part08_http", "scripts/check_part_08_ui.py")
fixtures = read_helper("part08_sources", "tests/integration/test_grounded_generation.py")


@contextlib.contextmanager
def local_app(service):
    import uvicorn

    with TemporaryDirectory(prefix="rag-ui-suite-") as workspace, socket.socket() as listener, patch.dict(os.environ):
        configure_environment(Path(workspace))
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        endpoint = f"http://127.0.0.1:{port}"
        ui = create_app(service, UISettings(port=port), True, [ROOT, Path.home(), Path(workspace)])
        server = uvicorn.Server(uvicorn.Config(ui, access_log=False, log_level="error", ws="none"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 6
            while not server.started:
                if monotonic() > deadline or not thread.is_alive():
                    raise RuntimeError("Local Gradio test server failed to start")
                sleep(.02)
            yield endpoint, ui.answer_index
        finally:
            server.should_exit = True
            thread.join(7)
            if thread.is_alive():
                raise RuntimeError("Local Gradio test server failed to stop")
    with socket.socket() as check:
        if check.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("Local Gradio test socket survived shutdown")


class SimulatedTimeout:
    def __init__(self):
        self.dead = False
        self.process = type("ModelProcess", (), {"exitcode": None})()

    def score(self, *_):
        self.dead = True
        raise TimeoutError


class LocalGradioTests(unittest.TestCase):
    def test_conflict_uses_real_backend_decision_through_queue(self):
        records = (
            fixtures.source("atlas-first", "Atlas teslimi üç iş günü sürer."),
            fixtures.source("atlas-second", "Atlas teslimi beş iş günü sürer."),
        )
        engine, profile = fixtures.fixture(*records)
        with AnswerService(ROOT, Settings(), "TEST_DOUBLE") as service:
            service.state, service.index = "READY", engine.index
            service.qa = GroundedQA(engine, profile, service.settings, service.mode)
            with local_app(service) as (base, index):
                result = probe.answer(base, index, "Atlas teslimi kaç iş günü sürer?")
            self.assertEqual(result["status"], "Çelişkili kaynaklar")
            self.assertEqual(result["source_count"], 0)

    def test_simulated_timeout_clears_citations_and_degrades_readiness(self):
        with AnswerService(ROOT, Settings(), "TEST_DOUBLE") as service:
            service.start(RETRIEVAL_CONFIG, "python-test-double", None, None, allow_undated=True)
            service.mode = service.qa.mode = "LOCAL_PRETRAINED"
            service.worker = service.qa.provider = SimulatedTimeout()
            with local_app(service) as (base, index):
                result = probe.answer(base, index, probe.QUESTIONS["direct"])
                self.assertEqual(result["status"], "İşlem zaman aşımına uğradı")
                self.assertEqual(result["source_count"], 0)
                with probe.fetch(base, "/healthz") as health:
                    self.assertEqual(health.status, 503)
                    self.assertEqual(json.load(health)["state"], "DEGRADED")
                result = probe.answer(base, index, probe.QUESTIONS["direct"])
                self.assertEqual(result["status"], "Yerel model hazır değil")
                self.assertIn("yeniden başlatın", result["answer"])

    def test_single_shared_queue_rejects_a_fourth_request(self):
        entered, release = Event(), Event()
        with AnswerService(ROOT, Settings(), "TEST_DOUBLE") as service:
            service.start(RETRIEVAL_CONFIG, "python-test-double", None, None, allow_undated=True)
            original = service.answer

            def held(question):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError
                return original(question)

            with patch.object(service, "answer", side_effect=held):
                with local_app(service) as (base, index):
                    try:
                        for expected in (200, 200, 200, 503):
                            _, response = probe.action(base, index, probe.QUESTIONS["direct"])
                            with response:
                                self.assertEqual(response.status, expected)
                                if expected == 503:
                                    self.assertIn("Sistem meşgul", json.load(response)["detail"])
                            self.assertTrue(entered.wait(3))
                    finally:
                        release.set()

    def test_missing_model_reports_unavailable_without_fallback(self):
        with AnswerService(ROOT, Settings(), "LOCAL_PRETRAINED") as service:
            service.start(RETRIEVAL_CONFIG, "faiss", None, None)
            with local_app(service) as (base, index):
                with probe.fetch(base, "/healthz") as health:
                    self.assertEqual(health.status, 503)
                    status = json.load(health)
                    self.assertFalse(status["model_ready"])
                    self.assertEqual(status["mode"], "LOCAL_PRETRAINED")
                result = probe.answer(base, index, probe.QUESTIONS["direct"])
                self.assertEqual(result["source_count"], 0)
                self.assertEqual(result["status"], "Yerel model hazır değil")
