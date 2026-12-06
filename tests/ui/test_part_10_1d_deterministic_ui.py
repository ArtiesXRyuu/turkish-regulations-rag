"""UI mount test for opt-in zero-LLM DETERMINISTIC_EXTRACTIVE Gradio prototype mode."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_chatbot.grounded.service import (
    DETERMINISTIC_RESEARCH_CONFIG,
    RETRIEVAL_CONFIG,
    AnswerService,
)
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.ui import server as ui_server

REPO_ROOT = Path(__file__).resolve().parents[2]


class Part101dDeterministicUiTests(unittest.TestCase):
    def test_gradio_ui_app_mounts_in_deterministic_extractive_mode(self) -> None:
        det_cfg = Settings(**read_json(REPO_ROOT, DETERMINISTIC_RESEARCH_CONFIG)[0])
        ui_cfg = ui_server.UISettings(**read_json(REPO_ROOT, ui_server.DEFAULT_CONFIG)[0])
        with tempfile.TemporaryDirectory() as tmpdir, AnswerService(REPO_ROOT, det_cfg, "DETERMINISTIC_EXTRACTIVE") as svc:
            svc.start(RETRIEVAL_CONFIG, "python-test-double", None, None, allow_undated=True)
            app = ui_server.create_app(svc, ui_cfg, True, (REPO_ROOT, Path.home(), Path(tmpdir)))
            self.assertIsNotNone(app)


if __name__ == "__main__":
    unittest.main()
