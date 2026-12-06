#!/usr/bin/env python3
"""Generate Milestone B01 baseline, environment, integrity, and PART 10.1a crosswalk records."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.common import get_system_resources
from scripts.diagnostics.gguf_runtime import LLAMA_CPP_RELEASE, OFFICIAL_GGUF_CATALOG

OUT_DIR = REPO_ROOT / "evidence/architecture-remediation-part-10-1b"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_seccomp() -> bool:
    if sys.platform != "linux":
        return False
    try:
        ctypes.CDLL("libseccomp.so.2")
        return True
    except OSError:
        return False


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. repository-verification.json
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    main_sha = subprocess.check_output(["git", "rev-parse", "main"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO_ROOT, text=True).strip()
    repo_verif = {
        "phase": "PART-10.1b",
        "repository": "ArtiesXRyuu/turkish-regulations-rag",
        "visibility": "PRIVATE",
        "merged_pr_10_commit": main_sha,
        "branch": branch,
        "branch_start_commit": head,
        "package_version_at_start": "0.9.0.dev0",
        "pr_10_merged": True,
        "working_tree_clean_at_branch_creation": True,
    }
    (OUT_DIR / "repository-verification.json").write_text(json.dumps(repo_verif, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. environment.json (freshly measured)
    res = get_system_resources()
    cgroup: dict[str, str | None] = {}
    for key, p in [("cpu_max", "/sys/fs/cgroup/cpu.max"), ("memory_max", "/sys/fs/cgroup/memory.max"), ("memory_current", "/sys/fs/cgroup/memory.current")]:
        cgroup[key] = Path(p).read_text(encoding="utf-8").strip() if Path(p).exists() else None
    swap_used_bytes = 0
    if Path("/proc/meminfo").exists():
        mem = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2 and parts[1].strip().split()[0].isdigit():
                mem[parts[0].strip()] = int(parts[1].strip().split()[0]) * 1024
        swap_used_bytes = max(0, mem.get("SwapTotal", 0) - mem.get("SwapFree", 0))

    mroot = REPO_ROOT / ".rag-models"
    artifacts_status: dict[str, Any] = {}
    for key, entry in OFFICIAL_GGUF_CATALOG.items():
        fpath = mroot / "gguf" / entry["filename"]
        if fpath.exists():
            sz = fpath.stat().st_size
            dig = sha256_file(fpath)
            artifacts_status[key] = {
                "present": True,
                "size_bytes": sz,
                "sha256_matches": (sz == entry["size_bytes"] and dig == entry["sha256"]),
            }
        else:
            artifacts_status[key] = {"present": False, "sha256_matches": False}

    llama_tar = mroot / f"llama-cpp-{LLAMA_CPP_RELEASE['tag']}" / LLAMA_CPP_RELEASE["asset"]
    llama_dir = mroot / f"llama-cpp-{LLAMA_CPP_RELEASE['tag']}" / f"llama-{LLAMA_CPP_RELEASE['tag']}"
    llama_status = {
        "release_tag": LLAMA_CPP_RELEASE["tag"],
        "archive_present": llama_tar.exists(),
        "archive_sha256_matches": llama_tar.exists() and sha256_file(llama_tar) == LLAMA_CPP_RELEASE["sha256"],
        "executable_present": (llama_dir / "llama-completion").exists(),
        "shared_libs_count": len(list(llama_dir.glob("*.so*"))) if llama_dir.exists() else 0,
    }
    key_pkgs = {
        d.metadata["Name"]: d.version
        for d in distributions()
        if d.metadata["Name"] in {"torch", "transformers", "faiss-cpu", "safetensors", "gradio", "uvicorn", "pytest", "bandit", "turkish-regulations-rag"}
    }
    env_doc = {
        "phase": "PART-10.1b",
        "measured_freshly": True,
        "hardware": res,
        "kernel": platform.release(),
        "cgroup": cgroup,
        "swap_used_bytes": swap_used_bytes,
        "libseccomp_available": check_seccomp(),
        "installed_key_packages": dict(sorted(key_pkgs.items())),
        "verified_gguf_artifacts": artifacts_status,
        "llama_cpp_runtime": llama_status,
        "local_32gb_workstation_accessed": False,
    }
    (OUT_DIR / "environment.json").write_text(json.dumps(env_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. historical-baseline.json & historical-evidence-integrity.json
    p10_manifest = json.loads((REPO_ROOT / "data/evaluation/part-10/manifest.json").read_text(encoding="utf-8"))
    p10_checks = {
        fname: (sha256_file(REPO_ROOT / "data/evaluation/part-10" / fname) == expected)
        for fname, expected in p10_manifest["files"].items()
    }
    m3_path = REPO_ROOT / "evidence/model-selection-part-10-1a/m3-qwen3-1-7b-results.jsonl"
    m4_path = REPO_ROOT / "evidence/model-selection-part-10-1a/m4-qwen3-4b-results.jsonl"
    integrity = {
        "phase": "PART-10.1b",
        "part_10_dataset_manifest_sha256": sha256_file(REPO_ROOT / "data/evaluation/part-10/manifest.json"),
        "part_10_dataset_files_verified": all(p10_checks.values()),
        "part_10_file_checks": p10_checks,
        "m3_results_rows": sum(1 for l in m3_path.read_text(encoding="utf-8").splitlines() if l.strip()),
        "m3_results_sha256": sha256_file(m3_path),
        "m4_results_rows": sum(1 for l in m4_path.read_text(encoding="utf-8").splitlines() if l.strip()),
        "m4_results_sha256": sha256_file(m4_path),
        "phase04_manifest_sha256": sha256_file(REPO_ROOT / "evidence/oracle-diagnostics/phase-04/manifest.json"),
    }
    (OUT_DIR / "historical-evidence-integrity.json").write_text(json.dumps(integrity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    baseline = {
        "phase": "PART-10.1b",
        "part_10_locked_historical": {
            "recall_at_10": 0.975,
            "complete_evidence_delivered": "6/40 (15.0%)",
            "complete_correct_grounded_answers": "3/40 (7.5%)",
            "false_abstentions": "37/40",
            "correct_negative_abstentions": "19/20",
            "abstention_precision": "19/56 (33.9%)",
            "published_citation_support": "3/3",
            "end_to_end_p95_s": 4.86,
        },
        "part_10_development_historical_d_shallow": {
            "recall_at_10": "40/40 (100.0%)",
            "complete_correct_grounded_answers": "4/40 (10.0%)",
            "correct_negative_abstentions": "20/20 (100.0%)",
        },
        "part_10_1a_oracle_comparison_development": {
            "qwen3_0_6b": {"O3": "13/40", "O4": "12/40", "O3_multi": "1/10", "O6_raw": "0/20", "O3_json": "36/40", "O4_json": "38/40", "O3_p95_s": 12.37},
            "qwen3_1_7b_q8_0": {"O3": "20/40", "O4": "12/40", "O3_multi": "3/10", "O6_raw": "4/20", "O3_json": "38/40", "O4_json": "35/40", "O3_p95_s": 42.53},
            "qwen3_4b_q4_k_m": {"O3": "26/40", "O4": "15/40", "O3_multi": "3/10", "O6_raw": "7/20", "O3_json": "40/40", "O4_json": "35/40", "O3_p95_s": 77.87, "O4_p95_s": 114.15},
        },
    }
    (OUT_DIR / "historical-baseline.json").write_text(json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 4. part-10-1a-acceptance-crosswalk.json (Section 5 requirement)
    crosswalk = {
        "phase": "PART-10.1b",
        "purpose": "Concise crosswalk reconciling original PART 10.1a A10A-01..A10A-25 assignment criterion meanings with preserved evidence without modifying historical outcomes.",
        "release_gate": "BLOCKED",
        "note": "Procedural completion is separated from standalone model quality acceptance.",
        "entries": [
            {"id": "A10A-01", "original_scope": "Repository baseline, branch, visibility", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/repository-verification.json"},
            {"id": "A10A-02", "original_scope": "PHASE 04 verbatim preservation & manifest", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/oracle-diagnostics/phase-04/manifest.json"},
            {"id": "A10A-03", "original_scope": "Methodology & polarity audit", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/methodology-audit.json"},
            {"id": "A10A-04", "original_scope": "Host environment measurement", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/environment.json"},
            {"id": "A10A-05", "original_scope": "Candidate model inventory & feasibility", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/candidate-model-inventory.json"},
            {"id": "A10A-06", "original_scope": "Resource preflight & transfer budget", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/model-resource-preflight.json"},
            {"id": "A10A-07", "original_scope": "Experimental runtime isolation & seccomp", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/runtime-selection.json"},
            {"id": "A10A-08", "original_scope": "Pinned runtime & GGUF SHA-256 verification", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/artifact-verification.json"},
            {"id": "A10A-09", "original_scope": "M0 PHASE 04 reference reproduction", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/m0-reference-reproduction.json"},
            {"id": "A10A-10", "original_scope": "M1 position & identifier bias", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/m1-position-bias-results.jsonl"},
            {"id": "A10A-11", "original_scope": "M2 Qwen3-0.6B task reformulation", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/m2-task-formulation-results.jsonl"},
            {"id": "A10A-12", "original_scope": "M3 Qwen3-1.7B evaluation", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/m3-qwen3-1-7b-results.jsonl"},
            {"id": "A10A-13", "original_scope": "Conditional M4 Qwen3-4B evaluation", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/m4-qwen3-4b-results.jsonl"},
            {"id": "A10A-14", "original_scope": "Existing verifier O5 audit", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/verifier-comparison.json"},
            {"id": "A10A-15", "original_scope": "Paired statistical uncertainty analysis", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/statistical-analysis.json"},
            {"id": "A10A-16", "original_scope": "Standalone O3 >= 32/40 quality objective", "execution_status": "PASS", "quality_status": "FAIL", "evidence": "evidence/model-selection-part-10-1a/model-comparison.json", "measured": "Best 26/40 (Qwen3-4B)"},
            {"id": "A10A-17", "original_scope": "Standalone O4 >= 32/40 quality objective", "execution_status": "PASS", "quality_status": "FAIL", "evidence": "evidence/model-selection-part-10-1a/model-comparison.json", "measured": "Best 15/40 (Qwen3-4B)"},
            {"id": "A10A-18", "original_scope": "Standalone multi_evidence >= 7/10 objective", "execution_status": "PASS", "quality_status": "FAIL", "evidence": "evidence/model-selection-part-10-1a/category-level-results.json", "measured": "Best 3/10 O3, 0/10 O4"},
            {"id": "A10A-19", "original_scope": "Standalone polarity >= 80% objective", "execution_status": "PASS", "quality_status": "PARTIAL", "evidence": "evidence/model-selection-part-10-1a/polarity-analysis.json", "measured": "M2-D 6/7 isolated vs 1/7 joint O4"},
            {"id": "A10A-20", "original_scope": "Standalone O6 raw abstention >= 16/20 objective", "execution_status": "PASS", "quality_status": "FAIL", "evidence": "evidence/model-selection-part-10-1a/negative-control-results.json", "measured": "Best 7/20 (Qwen3-4B)"},
            {"id": "A10A-21", "original_scope": "Overall valid JSON >= 95% across conditions", "execution_status": "PASS", "quality_status": "PARTIAL", "evidence": "evidence/model-selection-part-10-1a/model-comparison.json", "measured": "4B: O3 40/40, O6 19/20, O4 35/40 (94/100=94.0%)"},
            {"id": "A10A-22", "original_scope": "Full deterministic regression incl. UI tests", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/regression-test-summary.json"},
            {"id": "A10A-23", "original_scope": "Repository security + Bandit high gate", "execution_status": "PASS", "quality_status": "N/A", "evidence": "evidence/model-selection-part-10-1a/security-verification.json"},
            {"id": "A10A-24", "original_scope": "Documentation, Candidate B design, ROADMAP/CHANGELOG", "execution_status": "PASS", "quality_status": "N/A", "evidence": "docs/candidate-b-implementation-design.md"},
            {"id": "A10A-25", "original_scope": "Single reviewed PR #10 with passing Ubuntu/Windows CI", "execution_status": "PASS", "quality_status": "N/A", "evidence": "Merged as 8d5f2eef6546a255ff3e1ff5c848b700518261f6"},
        ],
    }
    (OUT_DIR / "part-10-1a-acceptance-crosswalk.json").write_text(json.dumps(crosswalk, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated Milestone B01 evidence records.")


if __name__ == "__main__":
    main()
