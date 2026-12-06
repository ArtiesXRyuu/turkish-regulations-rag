#!/usr/bin/env python3
"""Freeze revised PART 10.1d application, config, evaluator, and runner identities BEFORE fresh dataset authoring."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "evidence/targeted-remediation-part-10-1d"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def _collect_hashes(paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(paths):
        if p.is_file() and "__pycache__" not in p.parts:
            rel = p.relative_to(REPO_ROOT).as_posix()
            out[rel] = _sha256_file(p)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_hashes = _collect_hashes(list((REPO_ROOT / "src/rag_chatbot").rglob("*.py")))
    cfg_hashes = _collect_hashes(list((REPO_ROOT / "configs").rglob("*")))
    eval_hashes = _collect_hashes([
        REPO_ROOT / "scripts/diagnostics/evaluate_part_10_1d.py",
        REPO_ROOT / "scripts/diagnostics/run_part_10_1d_benchmark.py",
    ])
    combined_payload = json.dumps(
        {"src": src_hashes, "configs": cfg_hashes, "evaluator": eval_hashes},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    combined_sha = hashlib.sha256(combined_payload).hexdigest()

    identities: dict[str, Any] = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_before_fresh_dataset_creation": True,
        "git_head_before_freeze_commit": _git_head(),
        "combined_application_sha256": combined_sha,
        "src_files_sha256": src_hashes,
        "config_files_sha256": cfg_hashes,
        "evaluator_files_sha256": eval_hashes,
    }
    id_path = OUT_DIR / "revised-application-identities.json"
    id_path.write_text(json.dumps(identities, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    protocol: dict[str, Any] = {
        "protocol_id": "PART-10.1d-FRESH-LOCKED-VALIDATION-V1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_before_fresh_dataset_creation": True,
        "frozen_identities_file": id_path.relative_to(REPO_ROOT).as_posix(),
        "combined_application_sha256": combined_sha,
        "as_of_date": "2026-12-06",
        "dataset_target_root": "data/evaluation/part-10-1d",
        "dataset_design_contract": {
            "total_documents": 20,
            "total_questions": 100,
            "answerable_questions": 60,
            "negative_questions": 40,
            "strata": {
                "A1_direct_and_authority": 15,
                "A2_turkish_paraphrases": 15,
                "A3_multi_evidence_and_cross_reference": 15,
                "A4_scope_condition_exception_duration_modality": 15,
                "N1_in_domain_absent": 10,
                "N2_out_of_domain_or_missing_entity": 10,
                "N3_temporal_eligibility_and_conflict": 10,
                "N4_adversarial_and_ambiguous": 10,
            },
            "formats_required": ["txt", "pdf", "docx", "xlsx"],
            "disjoint_from": ["PART 06", "PART 07", "PART 10", "PART 10.1c"],
            "independent_subagent_isolation": True,
        },
        "profiles": {
            "A": {
                "id": "A_deterministic_bert_extractive_v2",
                "mode": "TEST_DOUBLE",
                "llm_calls": 0,
                "retriever": "dbmdz/bert-base-turkish-cased (b6e1de16c983e0f2c70664591ea3f22810072608) + BM25 + FAISS",
            },
            "B": {
                "id": "B_hybrid_candidate_b_v2_qwen3_1_7b_q8_0",
                "mode": "LOCAL_PRETRAINED",
                "selection_strategy": "hybrid_disambiguate",
                "model": "Qwen/Qwen3-1.7B-GGUF:Q8_0 (90862c4b9d2787eaed51d12237eafdfe7c5f6077)",
                "runtime": "llama.cpp b13019 + libseccomp EPERM_DENIED",
            },
        },
        "mandatory_quality_objectives_section_25": {
            "macro_recall_at_10": ">= 0.90",
            "complete_effective_evidence_delivery": ">= 54/60",
            "strict_complete_grounded_answers": ">= 48/60",
            "complete_multi_evidence_answers": ">= 11/15",
            "deliberate_negative_abstention": ">= 36/40",
            "abstention_precision": ">= 0.80",
            "individual_citation_factual_support": ">= 0.95",
            "unsupported_factual_claim_rate": "<= 0.05",
            "accepted_fabricated_citations": "0",
            "source_eligibility_bypasses": "0",
            "warm_end_to_end_p95_seconds": "<= 8.0 s",
        },
        "anti_leakage_rules": [
            "Zero inspection of src/rag_chatbot/, data/evaluation/part-10/, data/evaluation/part-10-1c/, or evidence/ by dataset author.",
            "Strict label isolation during benchmark execution (labels.json never read by runner).",
            "Single final execution on fresh locked dataset; ZERO post-exposure tuning of code, prompts, thresholds, or dataset.",
            "Human review package generated for all 100 questions and explicitly marked BLOCKED_NOT_PERFORMED without fabricating scores.",
        ],
    }
    proto_path = OUT_DIR / "frozen-fresh-protocol.json"
    proto_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"combined_application_sha256": combined_sha, "src_files": len(src_hashes), "config_files": len(cfg_hashes)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
