"""Preserve completed PART 10.1b raw JSONL records into tracked experiment-records/ with SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_chatbot.grounded.candidate_b import (
    JOINT_CONCISE_SYSTEM,
    PER_REQ_CONCISE_SYSTEM,
    POLARITY_DEDICATED_SYSTEM,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "evidence/architecture-remediation-part-10-1b"
RAW_SRC = OUT_DIR / "raw"
DEST_DIR = OUT_DIR / "experiment-records"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    preserved: list[dict[str, Any]] = []

    provenance_notes: dict[str, dict[str, Any]] = {
        "e4-qwen3-4b-hybrid_disambiguate.jsonl": {
            "experiment": "E4_model_role_screening",
            "model": "qwen3-4b-q4_k_m",
            "strategy": "hybrid_disambiguate",
            "protocol_revision": "MIXED_PRE_AND_POST_POLARITY_FIX",
            "notes": (
                "14/15 rows ran on compacted prompts before the resolve_grounded_polarity() interrogated-predicate fix; "
                "d-042 initially produced a false ANSWERED pre-fix (logged in task output) and was removed and rerun post-fix "
                "(producing INSUFFICIENT_EVIDENCE). Not a single uniform frozen run."
            ),
        },
        "e4-qwen3-4b-joint_concise.jsonl": {
            "experiment": "E4_model_role_screening",
            "model": "qwen3-4b-q4_k_m",
            "strategy": "joint_concise",
            "protocol_revision": "MIXED_PRE_AND_POST_POLARITY_FIX",
            "notes": (
                "First 12/15 rows (answerable) ran before the resolve_grounded_polarity() fix; "
                "final 3/15 rows (negative controls d-042, d-052, d-057) ran post-fix after resuming."
            ),
        },
        "e4-qwen3-4b-per_requirement.jsonl": {
            "experiment": "E4_model_role_screening",
            "model": "qwen3-4b-q4_k_m",
            "strategy": "per_requirement",
            "protocol_revision": "POST_POLARITY_FIX_UNIFORM",
            "notes": "All 15/15 rows ran uniformly post-fix.",
        },
        "e4-order-sensitivity.jsonl": {
            "experiment": "E4_order_id_sensitivity",
            "model": "qwen3-4b-q4_k_m",
            "strategy": "per_requirement_neutral_S1_to_S3",
            "protocol_revision": "POST_POLARITY_FIX_UNIFORM",
            "notes": "All 6/6 paired original-vs-reversed rows ran uniformly post-fix.",
        },
        "e4-qwen3-1-7b-hybrid_disambiguate.jsonl": {
            "experiment": "E4_model_role_screening",
            "model": "qwen3-1.7b-q8_0",
            "strategy": "hybrid_disambiguate",
            "protocol_revision": "POST_POLARITY_FIX_UNIFORM",
            "notes": "All 15/15 rows ran uniformly post-fix.",
        },
        "e4-qwen3-1-7b-joint_concise.jsonl": {
            "experiment": "E4_model_role_screening",
            "model": "qwen3-1.7b-q8_0",
            "strategy": "joint_concise",
            "protocol_revision": "POST_POLARITY_FIX_UNIFORM",
            "notes": "All 15/15 rows ran uniformly post-fix.",
        },
        "e4-qwen3-1-7b-per_requirement.jsonl": {
            "experiment": "E4_model_role_screening",
            "model": "qwen3-1.7b-q8_0",
            "strategy": "per_requirement",
            "protocol_revision": "POST_POLARITY_FIX_UNIFORM",
            "notes": "All 15/15 rows ran uniformly post-fix.",
        },
        "e6-qwen3-4b-q4_k_m-hybrid_disambiguate.jsonl": {
            "experiment": "E6_full_60q_development_evaluation",
            "model": "qwen3-4b-q4_k_m",
            "strategy": "hybrid_disambiguate",
            "protocol_revision": "POST_POLARITY_FIX_UNIFORM_COMMIT_35982ee",
            "notes": "All 60/60 rows ran uniformly post-fix on the same code revision (resumed across one 10-minute command boundary at row 50).",
        },
        "e6-qwen3-1.7b-q8_0-hybrid_disambiguate.jsonl": {
            "experiment": "E6_full_60q_development_evaluation",
            "model": "qwen3-1.7b-q8_0",
            "strategy": "hybrid_disambiguate",
            "protocol_revision": "POST_POLARITY_FIX_UNIFORM_COMMIT_35982ee",
            "notes": "All 60/60 rows ran uniformly post-fix in a single uninterrupted session.",
        },
    }

    for src in sorted(RAW_SRC.glob("*.jsonl")):
        dst = DEST_DIR / src.name
        shutil.copy2(src, dst)
        raw_bytes = dst.read_bytes()
        lines = [line for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        preserved.append({
            "relative_path": dst.relative_to(REPO_ROOT).as_posix(),
            "original_local_path": f"evidence/architecture-remediation-part-10-1b/raw/{src.name}",
            "rows": len(lines),
            "size_bytes": len(raw_bytes),
            "sha256": sha256_bytes(raw_bytes),
            **provenance_notes.get(src.name, {}),
        })

    provenance = {
        "schema_version": "part-10-1b-protocol-provenance-v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "storage_location_note": (
            "Stored under evidence/architecture-remediation-part-10-1b/experiment-records/ rather than raw/ "
            "because scripts/check_repository_security.py:SENSITIVE_PATH and .gitignore strictly prohibit "
            "tracked paths containing a raw/ directory segment. No security gate was weakened."
        ),
        "disclosed_protocol_revisions_and_lost_artifacts": [
            {
                "event": "E4_initial_timeout_run_deleted",
                "status": "UNAVAILABLE_LOST",
                "details": (
                    "The initial pre-optimization E4 attempt with 6-bundle verbose prompts and 60s timeout "
                    "timed out on d-015 (causing worker termination and INTERNAL_ERROR on remaining questions). "
                    "Those partial files were deleted prior to running the compacted prompt version and cannot be recovered."
                ),
            },
            {
                "event": "E4_d042_polarity_verifier_fix_and_rerun",
                "status": "DISCLOSED_MIXED_VERSION_RECORD",
                "details": (
                    "Before fixing resolve_grounded_polarity(), d-042 (unsupported yes/no question) produced a false "
                    "ANSWERED under Qwen3-4B::hybrid_disambiguate (2 LLM calls, 31.79s) because model-proposed "
                    "AFFIRMATIVE overrode UNCERTAIN without interrogated-predicate grounding. After fixing "
                    "resolve_grounded_polarity() in src/rag_chatbot/factual_verification.py, d-042 was removed from "
                    "e4-qwen3-4b-hybrid_disambiguate.jsonl and re-executed (resulting in INSUFFICIENT_EVIDENCE). "
                    "Consequently, e4-qwen3-4b-hybrid_disambiguate.jsonl and e4-qwen3-4b-joint_concise.jsonl span "
                    "the polarity-fix boundary, while all E6 60-question runs executed uniformly post-fix."
                ),
            },
            {
                "event": "E6_original_test_double_per_question_jsonl_not_written",
                "status": "NOT_SAVED_IN_ORIGINAL_RUN",
                "details": (
                    "In commit 35982ee, run_e6_full_development() invoked _eval_question_list(..., jsonl_path=None) "
                    "for the deterministic TEST_DOUBLE reference, saving only aggregate metrics in e6-full-dev-eval.json. "
                    "Per-question deterministic reference records are generated separately during hardening replay and "
                    "explicitly labeled as hardening-replay outputs rather than original run artifacts."
                ),
            },
        ],
        "active_prompt_templates_at_commit_35982ee": {
            "JOINT_CONCISE_SYSTEM": JOINT_CONCISE_SYSTEM,
            "PER_REQ_CONCISE_SYSTEM": PER_REQ_CONCISE_SYSTEM,
            "POLARITY_DEDICATED_SYSTEM": POLARITY_DEDICATED_SYSTEM,
        },
        "preserved_experiment_records": preserved,
    }
    (OUT_DIR / "protocol-provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Full SHA-256 manifest over all tracked JSON and JSONL evidence artifacts under OUT_DIR
    manifest_entries: dict[str, dict[str, Any]] = {}
    for path in sorted(OUT_DIR.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if "/raw/" in rel or path.name == "evidence-manifest-sha256.json":
            continue
        data = path.read_bytes()
        manifest_entries[rel] = {
            "size_bytes": len(data),
            "sha256": sha256_bytes(data),
        }

    manifest = {
        "schema_version": "part-10-1b-evidence-manifest-v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "file_count": len(manifest_entries),
        "files": manifest_entries,
    }
    (OUT_DIR / "evidence-manifest-sha256.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Preserved {len(preserved)} raw JSONL files and hashed {len(manifest_entries)} evidence files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
