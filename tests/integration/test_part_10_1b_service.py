"""Integration test verifying opt-in Candidate B through shared AnswerService and UI cards."""

from __future__ import annotations

import unittest
from pathlib import Path

from rag_chatbot.grounded.service import AnswerService, CANDIDATE_B_CONFIG, RETRIEVAL_CONFIG
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.ui.rendering import cards

ROOT = Path(__file__).resolve().parents[2]


class CandidateBServiceIntegrationTests(unittest.TestCase):
    def test_shared_answer_service_and_ui_cards_with_neutral_ids(self):
        opt_in = Settings(**read_json(ROOT, CANDIDATE_B_CONFIG)[0])
        with AnswerService(ROOT, opt_in, "TEST_DOUBLE") as service:
            service.start(RETRIEVAL_CONFIG, "python-test-double", None, None, allow_undated=True)
            health = service.health()
            self.assertTrue(health["ready"])
            self.assertEqual(health["architecture"], "candidate-b-v1")
            out = service.answer("Kayıt yenilemede hangi belge verilir?")
            self.assertEqual(out["status"], "ANSWERED")
            self.assertTrue(all(c["id"].startswith("S") for c in out["citations"]))
            html = cards(out, service.index)
            self.assertIn("[S1]", html)
