"""Integration tests verifying PART 10.1d fresh locked dataset manifest, parsers, and verbatim spans."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import pytest

from rag_chatbot.advanced_chunks import project
from rag_chatbot.document_input import Limits
from rag_chatbot.document_parsers import parse_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "data/evaluation/part-10-1d"


@pytest.mark.integration
@pytest.mark.model_free
class Part101dFreshDatasetIntegrityTests(unittest.TestCase):
    def test_manifest_sha256_and_label_isolation_contract(self) -> None:
        manifest = json.loads((DATASET_ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["total_documents"], 20)
        self.assertEqual(manifest["total_questions"], 100)
        for rel, exp_sha in manifest["files"].items():
            p = DATASET_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing dataset file: {rel}")
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(actual, exp_sha, f"SHA-256 mismatch: {rel}")

        questions = json.loads((DATASET_ROOT / "questions.json").read_text(encoding="utf-8"))
        self.assertEqual(len(questions), 100)
        for q in questions:
            self.assertEqual(set(q.keys()), {"id", "question"})

    def test_all_20_corpus_files_parse_and_gold_spans_match_projection_verbatim(self) -> None:
        registry = json.loads((DATASET_ROOT / "registry.json").read_text(encoding="utf-8"))
        labels = json.loads((DATASET_ROOT / "labels.json").read_text(encoding="utf-8"))
        self.assertEqual(len(registry), 20)
        self.assertEqual(len(labels), 100)

        proj_by_ver: dict[str, tuple[str, str]] = {}
        for rec in registry:
            raw = (DATASET_ROOT / rec["source_path"]).read_bytes()
            res = parse_bytes(rec["document_id"], rec["document_type"], raw, Limits())
            self.assertEqual(res.status, "SUCCESS", f"Parser failed on {rec['source_path']}: {res.status}")
            proj, _ = project(res.blocks)
            proj_by_ver[rec["version_id"]] = (proj, rec["document_type"])

        pdf_wrapped = 0
        xlsx_multiline = 0
        for lbl in labels:
            for ev in lbl.get("evidence", []):
                proj, dtype = proj_by_ver[ev["version_id"]]
                s0, s1 = int(ev["span"][0]), int(ev["span"][1])
                self.assertEqual(proj[s0:s1], ev["quote"], f"Span quote mismatch on {lbl['id']}")
                if dtype == "pdf" and "\n" in ev["quote"]:
                    pdf_wrapped += 1
                if dtype == "xlsx" and "\n" in ev["quote"]:
                    xlsx_multiline += 1

        self.assertGreaterEqual(pdf_wrapped, 20)
        self.assertGreaterEqual(xlsx_multiline, 10)


if __name__ == "__main__":
    unittest.main()
