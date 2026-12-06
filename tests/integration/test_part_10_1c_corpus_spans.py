"""Integration verification for PART 10.1c TXT/PDF/DOCX/XLSX corpus parsing and exact projected spans."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_chatbot.advanced_chunks import project
from rag_chatbot.document_input import Limits
from rag_chatbot.document_parsers import parse_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "data/evaluation/part-10-1c"


@pytest.mark.model_free
@pytest.mark.documents
def test_part_10_1c_corpus_parsing_and_exact_spans() -> None:
    registry = json.loads((DATASET_ROOT / "registry.json").read_text(encoding="utf-8"))
    labels = json.loads((DATASET_ROOT / "labels.json").read_text(encoding="utf-8"))

    assert {"txt", "pdf", "docx", "xlsx"}.issubset({r["document_type"] for r in registry})
    assert {"ACTIVE", "SUPERSEDED", "UNKNOWN"}.issubset({r["status"] for r in registry})

    projections: dict[str, str] = {}
    diacritics: set[str] = set()
    for rec in registry:
        raw = (DATASET_ROOT / rec["source_path"]).read_bytes()
        parsed = parse_bytes(rec["document_id"], rec["document_type"], raw, Limits())
        assert parsed.status == "SUCCESS", f"Parser failed for {rec['source_path']}: {parsed.status}"
        proj, _ = project(parsed.blocks)
        assert proj.startswith("KURGUSAL TEST BELGESİ")
        projections[rec["version_id"]] = proj
        for ch in "çğıİöşüÇĞÖŞÜ":
            if ch in proj:
                diacritics.add(ch)
    assert len(diacritics) == 12

    for lbl in labels:
        for ev in lbl["evidence"]:
            proj = projections[ev["version_id"]]
            s, e = int(ev["span"][0]), int(ev["span"][1])
            assert proj[s:e] == ev["quote"], f"Span mismatch for {lbl['id']}"
