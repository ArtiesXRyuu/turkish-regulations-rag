"""Model-free contract, manifest, label-isolation, and immutability tests for PART 10.1c."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from rag_chatbot.advanced_chunks import project
from rag_chatbot.document_input import Limits
from rag_chatbot.document_parsers import parse_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "data/evaluation/part-10-1c"
EVIDENCE_ROOT = REPO_ROOT / "evidence/fresh-benchmark-part-10-1c"
PART_10_1B_ROOT = REPO_ROOT / "evidence/architecture-remediation-part-10-1b"

EXPECTED_STRATA = {
    "A1_direct_and_authority": 15,
    "A2_turkish_paraphrases": 15,
    "A3_multi_evidence_and_cross_reference": 15,
    "A4_scope_condition_exception_duration_modality": 15,
    "N1_genuinely_unsupported": 10,
    "N2_numeric_unit_actor_authority_relation_mismatch": 10,
    "N3_conflicting_superseded_future_uncertain_version": 10,
    "N4_prompt_injection_and_misleading_source": 10,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.model_free
def test_part_10_1c_dataset_manifest_and_cardinality() -> None:
    manifest = json.loads((DATASET_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_documents"] == 20
    assert manifest["total_questions"] == 100
    for rel, expected_sha in manifest["files"].items():
        fpath = DATASET_ROOT / rel
        assert fpath.is_file(), f"Missing dataset file: {rel}"
        assert _sha256_file(fpath) == expected_sha, f"Hash mismatch: {rel}"

    questions = json.loads((DATASET_ROOT / "questions.json").read_text(encoding="utf-8"))
    labels = json.loads((DATASET_ROOT / "labels.json").read_text(encoding="utf-8"))
    assert len(questions) == 100
    assert len(labels) == 100
    assert [q["id"] for q in questions] == [l["id"] for l in labels]
    # Blind questions.json must never leak gold labels or strata
    for q in questions:
        assert set(q.keys()) == {"id", "question"}
    assert dict(Counter(l["stratum"] for l in labels)) == EXPECTED_STRATA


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


@pytest.mark.model_free
def test_part_10_1c_runner_label_isolation_and_frozen_app_integrity() -> None:
    runner_src = (REPO_ROOT / "scripts/diagnostics/run_part_10_1c_benchmark.py").read_text(encoding="utf-8")
    # Ensure runner never opens or references labels.json in executable code (only in docstring warning)
    code_lines = [line for line in runner_src.splitlines() if not line.lstrip().startswith(("#", "- ", '"', "'"))]
    assert not any(re.search(r"labels\.json", line) for line in code_lines)

    for meta_name in ("profile-a-run-metadata.json", "profile-b-run-metadata.json"):
        meta = json.loads((EVIDENCE_ROOT / "experiment-records" / meta_name).read_text(encoding="utf-8"))
        assert meta["labels_accessed_during_inference"] is False
        assert meta["answers_truncated"] is False
        assert meta["completed_questions"] == 100

    # Verify zero post-exposure application or config mutations
    frozen = json.loads((EVIDENCE_ROOT / "application-config-identities.json").read_text(encoding="utf-8"))
    for grp in ("src_files_sha256", "config_files_sha256"):
        for rel, exp_sha in frozen[grp].items():
            assert _sha256_file(REPO_ROOT / rel) == exp_sha, f"Modified after freeze: {rel}"


@pytest.mark.model_free
def test_part_10_1c_and_part_10_1b_evidence_manifests_intact() -> None:
    # PART 10.1b 36-file historical manifest remains immutable
    p101b = json.loads((PART_10_1B_ROOT / "evidence-manifest-sha256.json").read_text(encoding="utf-8"))
    p101b_files = p101b.get("files", p101b)
    assert len(p101b_files) == 36
    for rel, exp in p101b_files.items():
        exp_sha = exp["sha256"] if isinstance(exp, dict) else exp
        fpath = (REPO_ROOT / rel) if rel.startswith("evidence/") else (PART_10_1B_ROOT / rel)
        assert fpath.is_file() and _sha256_file(fpath) == exp_sha

    # PART 10.1c manifest integrity
    p101c = json.loads((EVIDENCE_ROOT / "evidence-manifest-sha256.json").read_text(encoding="utf-8"))
    assert p101c["file_count"] == len(p101c["files"])
    for rel, exp_sha in p101c["files"].items():
        fpath = EVIDENCE_ROOT / rel
        assert fpath.is_file(), f"Missing PART 10.1c evidence file: {rel}"
        assert _sha256_file(fpath) == exp_sha, f"PART 10.1c evidence hash mismatch: {rel}"
