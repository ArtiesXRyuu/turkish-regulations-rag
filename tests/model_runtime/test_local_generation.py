"""Opt-in actual Qwen3 and BERT CPU execution through the public CLI."""

import unittest
from pathlib import Path
from unittest.mock import patch

from rag_chatbot.grounded.cli import answer, register


class ActualGenerationTests(unittest.TestCase):
    def test_local_turkish_answer_has_validated_citation(self):
        import argparse
        import os

        parser = argparse.ArgumentParser()
        register(parser.add_subparsers(dest="command"))
        args = parser.parse_args([
            "answer", "--mode", "LOCAL_PRETRAINED", "--embedding-descriptor", "part-06.7-bert.json",
            "--allow-undated-fixtures", "--question", "Kayıt yenilemede hangi belge verilir?",
        ])
        root = Path(__file__).resolve().parents[2]
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1"}):
            self.assertEqual(Path.cwd(), root)
            output = answer(args)
        self.assertEqual(output["mode"], "LOCAL_PRETRAINED")
        self.assertEqual(output["status"], "ANSWERED")
        self.assertEqual(len(output["citations"]), 1)
        self.assertIn("mercan belgesi", output["citations"][0]["quote"])
        self.assertGreater(output["diagnostics"]["output_tokens"], 0)
        self.assertTrue(output["diagnostics"]["output_valid"])
