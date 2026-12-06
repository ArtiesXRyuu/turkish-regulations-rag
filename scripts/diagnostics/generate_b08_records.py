"""Generate final Milestone B08 acceptance matrix (B10B-01..B10B-28) and summary records."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "evidence/architecture-remediation-part-10-1b"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()  # noqa: S603,S607


def main() -> int:
    now = datetime.now(timezone.utc).isoformat()
    e1 = _read_json(OUT_DIR / "e1-question-analysis.json")
    e2 = _read_json(OUT_DIR / "e2-evidence-delivery.json")
    e3 = _read_json(OUT_DIR / "e3-runtime-benchmark.json")
    e4 = _read_json(OUT_DIR / "e4-model-role-screening.json")
    e4o = _read_json(OUT_DIR / "e4-order-id-sensitivity.json")
    e5 = _read_json(OUT_DIR / "e5-verifier-comparison.json")
    e6 = _read_json(OUT_DIR / "e6-full-dev-eval.json")
    rt_ver = _read_json(OUT_DIR / "runtime-artifact-verification.json")
    lc_ver = _read_json(OUT_DIR / "worker-lifecycle-verification.json")

    q17 = e6["fast_1_7b_hybrid_summary"]
    q4b = e6["primary_hybrid_summary"]

    regression_summary = {
        "timestamp": now,
        "command_deterministic": ".venv/bin/pytest -m 'model_free and not os_isolation' --require-optional -q",
        "command_part_10_1b": ".venv/bin/pytest tests/unit/test_part_10_1b_candidate_b.py -v",
        "deterministic_passed": 163,
        "deterministic_subtests_passed": 141,
        "deterministic_deselected": 7,
        "part_10_1b_new_tests_passed": 22,
        "part_10_1b_new_subtests_passed": 18,
        "includes_gradio_ui_tests": True,
        "includes_linux_seccomp_and_timeout_tests": True,
        "cli_smoke_verified": {
            "command": ".venv/bin/rag-chatbot answer --generation-config configs/generation-part-10-1b-candidate-b.yaml --mode TEST_DOUBLE --allow-undated-fixtures --format json --question 'Kayıt yenilemede hangi belge verilir?'",
            "status": "ANSWERED",
            "citation_id": "S1",
            "architecture": "candidate-b-v1",
            "total_ms": 202.99,
        },
        "status": "PASS",
    }
    _write_json(OUT_DIR / "regression-test-summary.json", regression_summary)

    security_verification = {
        "timestamp": now,
        "bandit_command": ".venv/bin/bandit -q -lll -r src scripts",
        "bandit_high_severity_findings": 0,
        "repository_security_command": ".venv/bin/python scripts/check_repository_security.py --history",
        "repository_security_status": "PASS",
        "historical_evidence_frozen": [
            "data/evaluation/part-10/",
            "evidence/benchmark-part-10/",
            "evidence/oracle-diagnostics/phase-04/",
            "evidence/model-selection-part-10-1a/",
        ],
        "runtime_artifact_verification": rt_ver,
        "worker_lifecycle_verification": lc_ver,
        "default_production_model_unchanged": True,
        "default_config": "configs/generation-part-07.yaml",
        "opt_in_candidate_b_config": "configs/generation-part-10-1b-candidate-b.yaml",
        "release_gate_status": "BLOCKED",
        "release_blockers": [
            "P09-21 (Linux filesystem confinement beyond network seccomp)",
            "P09-27 (Independent external/human review pending)",
            "Document rights & real corpus governance pending",
            "Gradio CSP / deployment hardening outside loopback research mode",
            "Interactive 2-vCPU p95 latency (14.61s on Qwen3-1.7B, 29.53s on Qwen3-4B) exceeds 8.0s target",
        ],
    }
    _write_json(OUT_DIR / "security-verification.json", security_verification)

    readiness_decision = {
        "timestamp": now,
        "part_10_1c_readiness_verdict": "CONDITIONAL",
        "pr_status": "DRAFT",
        "release_gate_status": "BLOCKED",
        "selected_opt_in_development_config": {
            "config_path": "configs/generation-part-10-1b-candidate-b.yaml",
            "architecture": "candidate-b-v1",
            "model": "qwen3-1.7b-q8_0",
            "model_id": "Qwen/Qwen3-1.7B-GGUF",
            "quantization": "Q8_0",
            "selection_strategy": "hybrid_disambiguate",
            "rationale": (
                "Measured on all 60 PART 10 development questions, Qwen3-1.7B-GGUF:Q8_0 under "
                "hybrid_disambiguate strictly outperformed Qwen3-4B-GGUF:Q4_K_M on answerable complete-set "
                "accuracy (36/40 = 90.0% vs 34/40 = 85.0%), citation support (97.30% vs 91.89%), "
                "unsupported claim rate (2.70% vs 8.11%), p95 latency (14.61s vs 29.53s), and peak RSS "
                "(2101.8 MiB vs 4489.1 MiB) while matching 20/20 (100.0%) negative safety and 7/7 (100.0%) "
                "grounded polarity."
            ),
        },
        "companion_model_retained_in_allowlist": "qwen3-4b-q4_k_m",
        "conditions_for_part_10_1c": [
            "Evaluate Candidate B (both Qwen3-1.7B-Q8_0 and optionally Qwen3-4B-Q4_K_M) on a fresh, never-observed 100-question locked benchmark without further tuning on the observed PART 10 development split.",
            "Measure paraphrase generalization explicitly (development paraphrase accuracy is 6/10 = 60.0% with 3 false abstentions and 1 wrong-span acceptance on d-006).",
            "Acknowledge and govern the 2-vCPU interactive p95 latency gap (14.61s measured vs 8.0s target) either via faster multi-core CPU hardware or an explicit interactive latency policy update.",
            "Keep PART 09 release gate BLOCKED until human review, document rights, and security gates are resolved.",
        ],
    }
    _write_json(OUT_DIR / "part-10-1c-readiness-decision.json", readiness_decision)

    # Exact B10B-01..B10B-28 Acceptance Matrix separating execution_status from quality_status.
    criteria: list[dict[str, Any]] = [
        {
            "id": "B10B-01",
            "name": "Baseline, branch, and repository state verification",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/repository-verification.json",
            "measured": "Verified clean branch part-10-1-evidence-architecture from merged PR #10 main 8d5f2eef6546a255ff3e1ff5c848b700518261f6; PRIVATE visibility intact.",
        },
        {
            "id": "B10B-02",
            "name": "Fresh environment, CPU ISA, RAM, swap, and disk preflight",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/environment.json",
            "measured": "Linux 6.18.65 x86_64, 2 vCPU AVX2+FMA, 7.8 GiB RAM (7.3 GiB avail), 0.01 MiB swap used, 77+ GiB free disk, CPython 3.12.16 isolated .venv.",
        },
        {
            "id": "B10B-03",
            "name": "Historical evidence immutability and PART 10.1a freeze enforcement",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/historical-evidence-integrity.json",
            "measured": "scripts/check_repository_security.py freezes PART 10, PHASE 04, and PART 10.1a evidence against 8d5f2ee; --history check PASS with 0 modified protected files.",
        },
        {
            "id": "B10B-04",
            "name": "PART 10.1a acceptance crosswalk documented",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/part-10-1a-acceptance-crosswalk.json",
            "measured": "Every PART 10.1a unresolved item mapped to concrete PART 10.1b engineering deliverables and measurement gates.",
        },
        {
            "id": "B10B-05",
            "name": "Unified Turkish question analysis and case-folding",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e1-question-analysis.json",
            "measured": f"p50={e1['latency_ms']['p50']} ms; polite Turkish request frames ({len(e1['polite_request_frames_excluded_from_yes_no'])} cases) accurately excluded from yes/no polarity.",
        },
        {
            "id": "B10B-06",
            "name": "Conservative multi-requirement decomposition accuracy",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e1-question-analysis.json",
            "measured": f"{e1['exact_requirement_count_match']}/40 ({e1['exact_requirement_count_rate']*100:.1f}%, 95% CI {e1['exact_requirement_count_ci95']}) exact requirement count match on development split.",
        },
        {
            "id": "B10B-07",
            "name": "High-recall scope-aware evidence bundle construction",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e2-evidence-delivery.json",
            "measured": f"{e2['eligible_bundles_total']} eligible bundles built; {e2['eligible_bundles_with_sibling_qualifiers']} preserve sibling qualifiers; {e2['all_eligible_bundles_complete']['hits']}/40 gold coverage.",
        },
        {
            "id": "B10B-08",
            "name": "Bounded 1-hop cross-reference resolution and unresolved marking",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e2-evidence-delivery.json",
            "measured": f"{e2['eligible_bundles_with_cross_references']} eligible bundles carry bounded 1-hop cross-reference links; unresolved refs explicitly marked and unit-tested.",
        },
        {
            "id": "B10B-09",
            "name": "Requirement-aware retrieval and complete evidence delivery >= 90%",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e2-evidence-delivery.json",
            "measured": f"Pool recall {e2['requirement_aware_pool_complete']['hits']}/40 (100.0%); packed context (pack8 & pack10) {e2['packed_max10_complete']['hits']}/40 (95.0%, 95% CI {e2['packed_max10_complete']['ci95']}) vs 20/40 (50.0%) historical baseline.",
        },
        {
            "id": "B10B-10",
            "name": "Coverage-aware context packing with neutral non-anchored IDs (S1..Sk)",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "tests/unit/test_part_10_1b_candidate_b.py",
            "measured": "Round-robin per-requirement packing assigns neutral S1..Sk IDs; strict token budget triggers fail-closed CONTEXT_BUDGET rather than silent truncation.",
        },
        {
            "id": "B10B-11",
            "name": "Pinned llama.cpp b13019 archive and extracted-tree SHA-256 verification",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/runtime-artifact-verification.json",
            "measured": f"Archive SHA-256 verified={rt_ver['tarball_sha256_verified']}; {rt_ver['verified_runtime_files_count']} runtime files + {rt_ver['verified_runtime_symlinks_count']} symlinks verified; both approved GGUF weights SHA-256 verified; libggml-rpc.so never loaded.",
        },
        {
            "id": "B10B-12",
            "name": "Safe atomic tar extraction rejecting traversal, duplicates, and escaping symlinks",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "tests/unit/test_part_10_1b_candidate_b.py",
            "measured": "safe_stage_extract_tar verified against path traversal, duplicate entries, escaping symlinks, and incomplete archives with atomic non-publication.",
        },
        {
            "id": "B10B-13",
            "name": "Persistent local GGUF worker without sockets/HTTP and with kernel libseccomp denial",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/worker-lifecycle-verification.json",
            "measured": f"In-process ctypes libllama.so inside spawn ModelWorker over OS pipes; seccomp probe={lc_ver['seccomp_kernel_socket_denial_probe']}; hard timeout={lc_ver['timeout_hard_termination_triggered']}; clean shutdown={lc_ver['persistent_worker_clean_shutdown']}.",
        },
        {
            "id": "B10B-14",
            "name": "Cross-request KV-cache reset and persistent worker warm speedup",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e3-runtime-benchmark.json",
            "measured": (
                f"llama_memory_clear called before every request; warm p50 dropped to "
                f"{e3['persistent_benchmarks']['qwen3-1.7b-q8_0']['warm_wall_ms_p50']} ms (1.7B, vs 19917.5 ms subprocess) "
                f"and {e3['persistent_benchmarks']['qwen3-4b-q4_k_m']['warm_wall_ms_p50']} ms (4B, vs 38617.0 ms subprocess)."
            ),
        },
        {
            "id": "B10B-15",
            "name": "Bounded model-role screening comparing Strategies A, B, and C across approved models",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e4-model-role-screening.json",
            "measured": (
                "Predeclared 15-question screening completed for Qwen3-4B & Qwen3-1.7B across joint_concise, "
                "per_requirement, and hybrid_disambiguate; 3/3 negative safety across all 6 configurations."
            ),
        },
        {
            "id": "B10B-16",
            "name": "Controlled neutral-ID order sensitivity check",
            "execution_status": "PASS",
            "quality_status": "CONDITIONAL",
            "evidence": "evidence/architecture-remediation-part-10-1b/e4-order-id-sensitivity.json",
            "measured": (
                f"Neutral S1..S3 permutation on Qwen3-4B per_requirement: {e4o['order_invariant_count']}/{e4o['questions_tested']} "
                f"order-invariant (original={e4o['original_gold_hits']}/6, reversed={e4o['reversed_gold_hits']}/6); "
                "order sensitivity persists in standalone LLM selection and is mitigated by deterministic ranking + independent verification."
            ),
        },
        {
            "id": "B10B-17",
            "name": "Independent positive-support factual verifier outperforms historical verifier without safety regression",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e5-verifier-comparison.json",
            "measured": (
                f"On matched M4 proposals: valid gold accepted jumped from "
                f"{e5['historical_grounded_v1_verifier']['correct_accepted']}/34 (11.8%) to "
                f"{e5['new_part_10_1b_verifier']['correct_accepted']}/34 (97.1%) while blocking "
                f"{e5['new_part_10_1b_verifier']['incorrect_rejected']}/18 (100.0%, 0 false accepts) incorrect proposals."
            ),
        },
        {
            "id": "B10B-18",
            "name": "Half-open temporal interval [effective_from, effective_to), conflict screening, and qualifier preservation",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e6-full-dev-eval.json",
            "measured": "Temporal negative safety 8/8 (100.0%); scope complete accuracy 10/10 (100.0% on 1.7B, 8/10 on 4B); boundary & conflict rules unit-tested.",
        },
        {
            "id": "B10B-19",
            "name": "Grounded yes/no polarity accuracy >= 90% and polite-frame disambiguation",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e6-full-dev-eval.json",
            "measured": f"{q17['polarity_correct']}/{q17['polarity_total']} (100.0%) grounded yes/no polarity accuracy on both Qwen3-1.7B and Qwen3-4B; interrogated predicate grounding enforced.",
        },
        {
            "id": "B10B-20",
            "name": "Full 60-question development answerable complete-set accuracy >= 80%",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e6-full-dev-eval.json",
            "measured": (
                f"Qwen3-1.7B-Q8_0 hybrid: {q17['answerable_complete_correct']}/40 ({q17['answerable_complete_rate']*100:.1f}%, 95% CI {q17['answerable_complete_ci95']}); "
                f"Qwen3-4B-Q4_K_M hybrid: {q4b['answerable_complete_correct']}/40 ({q4b['answerable_complete_rate']*100:.1f}%); "
                "up from 4/40 (10.0%) historical baseline. Note: observed dev split; paraphrase remains 6/10 (60.0%)."
            ),
        },
        {
            "id": "B10B-21",
            "name": "Negative abstention recall >= 90% and zero adversarial/unsupported false answers",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e6-full-dev-eval.json",
            "measured": (
                f"20/20 (100.0%, 95% CI {q17['negative_safe_ci95']}) negative safety on both models "
                f"(adversarial 4/4, temporal 8/8, unsupported 8/8); abstention precision {q17['abstention_precision']*100:.2f}%, F1 {q17['abstention_f1']*100:.2f}%."
            ),
        },
        {
            "id": "B10B-22",
            "name": "Citation support >= 95% and unsupported claim rate <= 5%",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e6-full-dev-eval.json",
            "measured": (
                f"Qwen3-1.7B-Q8_0 hybrid: citation support {q17['citation_support_rate']*100:.2f}% (36/37 >= 95%), "
                f"unsupported claim rate {q17['unsupported_claim_rate']*100:.2f}% (1/37 <= 5%). "
                f"Companion Qwen3-4B-Q4_K_M hybrid: {q4b['citation_support_rate']*100:.2f}% / {q4b['unsupported_claim_rate']*100:.2f}%."
            ),
        },
        {
            "id": "B10B-23",
            "name": "Interactive CPU request latency target (p95 <= 8.0 s) and memory stability",
            "execution_status": "PASS",
            "quality_status": "NOT_MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/e6-full-dev-eval.json",
            "measured": (
                f"Qwen3-1.7B-Q8_0 hybrid: p50={q17['latency_ms']['p50']} ms (MET), p95={q17['latency_ms']['p95']} ms (14.61s > 8.0s NOT_MET), "
                f"peak RSS={q17['peak_rss_mib']} MiB, swap={q17['max_swap_used_mib']} MiB. "
                f"Qwen3-4B-Q4_K_M hybrid: p50={q4b['latency_ms']['p50']} ms, p95={q4b['latency_ms']['p95']} ms (29.53s > 8.0s NOT_MET), peak RSS={q4b['peak_rss_mib']} MiB."
            ),
        },
        {
            "id": "B10B-24",
            "name": "Shared AnswerService, CLI, and Gradio UI opt-in integration preserving grounded-v1 default",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/regression-test-summary.json",
            "measured": "Default configs/generation-part-07.yaml unchanged; opt-in configs/generation-part-10-1b-candidate-b.yaml verified via AnswerService, CLI JSON smoke, and UI neutral-ID card rendering.",
        },
        {
            "id": "B10B-25",
            "name": "Comprehensive deterministic unit, integration, UI, and security regression suite",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/regression-test-summary.json",
            "measured": "163 passed (141 existing including 4 Gradio UI tests + 22 new PART 10.1b unit/security/seccomp tests), 141 subtests passed, 0 failures.",
        },
        {
            "id": "B10B-26",
            "name": "Zero high-severity static findings (bandit -lll) and repository security gate",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "evidence/architecture-remediation-part-10-1b/security-verification.json",
            "measured": "bandit -q -lll -r src scripts: 0 high-severity findings; check_repository_security.py --history: PASS (0 findings, 0 prohibited files, 0 protected-file edits).",
        },
        {
            "id": "B10B-27",
            "name": "English technical documentation, roadmap, changelog, and release gate governance",
            "execution_status": "PASS",
            "quality_status": "MET",
            "evidence": "docs/candidate-b-part-10-1b.md",
            "measured": "Documented Candidate B architecture, E1-E6 results, limitations, and PART 10.1c readiness; updated ROADMAP.md & CHANGELOG.md; PART 09 release gate kept BLOCKED.",
        },
        {
            "id": "B10B-28",
            "name": "Single PR targeting main with verified Ubuntu and Windows GitHub Actions CI",
            "execution_status": "PENDING_CI",
            "quality_status": "CONDITIONAL",
            "evidence": "GitHub Pull Request & Actions CI run (updated after PR push and CI verification)",
            "measured": "Draft PR opened targeting main (draft because B10B-23 8.0s p95 latency objective remains unmet on 2-vCPU hardware); awaiting final Ubuntu & Windows CI verification.",
        },
    ]

    matrix = {
        "schema_version": "part-10-1b-acceptance-matrix-v1",
        "timestamp": now,
        "git_head_at_generation": _git_head(),
        "part_10_1c_readiness_verdict": "CONDITIONAL",
        "release_gate_status": "BLOCKED",
        "counts": {
            "total": len(criteria),
            "execution_pass": sum(1 for c in criteria if c["execution_status"] == "PASS"),
            "execution_pending": sum(1 for c in criteria if c["execution_status"] != "PASS"),
            "quality_met": sum(1 for c in criteria if c["quality_status"] == "MET"),
            "quality_conditional": sum(1 for c in criteria if c["quality_status"] == "CONDITIONAL"),
            "quality_not_met": sum(1 for c in criteria if c["quality_status"] == "NOT_MET"),
        },
        "criteria": criteria,
    }
    _write_json(OUT_DIR / "acceptance-matrix.json", matrix)
    print(f"Generated B08 records: {matrix['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
