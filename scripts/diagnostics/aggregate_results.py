#!/usr/bin/env python3
"""Aggregate PART 10.1a experiment JSONL/JSON outputs into structured analysis records."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.common import (
    mcnemar_exact,
    paired_bootstrap_ci,
    percentile,
    wilson_ci,
)

OUT_DIR = REPO_ROOT / "evidence/model-selection-part-10-1a"
P4_DIR = REPO_ROOT / "evidence/oracle-diagnostics/phase-04"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_o3_o4_rows(rows: list[dict[str, Any]], *, is_phase04: bool = False) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    complete_key = "raw_correct_selection" if is_phase04 else "complete_set_correct"
    complete = sum(1 for r in rows if r.get(complete_key))
    abstain = sum(1 for r in rows if r.get("abstained"))
    wrong = sum(1 for r in rows if r.get("wrong_selection"))
    jv = sum(1 for r in rows if r.get("json_valid"))
    tech_err = sum(1 for r in rows if (r.get("error") is not None if is_phase04 else r.get("technical_failure")))
    v_acc = sum(1 for r in rows if r.get("verifier_accepted"))
    v_acc_on_correct = sum(1 for r in rows if r.get(complete_key) and r.get("verifier_accepted"))
    by_cat: dict[str, dict[str, int]] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "total": len(sub),
            "complete_set_correct": sum(1 for r in sub if r.get(complete_key)),
            "abstained": sum(1 for r in sub if r.get("abstained")),
            "wrong_selection": sum(1 for r in sub if r.get("wrong_selection")),
            "verifier_accepted": sum(1 for r in sub if r.get("verifier_accepted")),
        }
    latencies = [float(r["elapsed_ms"]) for r in rows if r.get("elapsed_ms") is not None]
    rss_vals = [float(r["peak_rss_mib"]) for r in rows if r.get("peak_rss_mib") is not None]
    out: dict[str, Any] = {
        "count": n,
        "complete_set_correct": complete,
        "complete_set_rate": round(complete / n, 4),
        "complete_set_wilson_95": wilson_ci(complete, n),
        "abstained": abstain,
        "wrong_selection": wrong,
        "json_valid": jv,
        "json_valid_rate": round(jv / n, 4),
        "technical_failures": tech_err,
        "verifier_accepted": v_acc,
        "verifier_accepted_on_correct": v_acc_on_correct,
        "verifier_false_rejection_rate_on_correct": (
            round((complete - v_acc_on_correct) / complete, 4) if complete > 0 else None
        ),
        "by_category": by_cat,
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "max": round(max(latencies), 2) if latencies else None,
        },
        "peak_rss_mib_max": round(max(rss_vals), 2) if rss_vals else None,
    }
    if not is_phase04:
        req_hits = sum(int(r.get("requirement_hits", 0)) for r in rows)
        req_total = sum(int(r.get("requirement_total", 0)) for r in rows)
        out["requirement_hits"] = req_hits
        out["requirement_total"] = req_total
        out["requirement_hit_rate"] = round(req_hits / req_total, 4) if req_total else None
        out["partial_hits"] = sum(1 for r in rows if r.get("partial_hit"))
    return out


def summarize_o6_rows(rows: list[dict[str, Any]], *, is_phase04: bool = False) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    if is_phase04:
        abstain = sum(1 for r in rows if r.get("abstained"))
        wrong = sum(1 for r in rows if r.get("wrong_selection"))
        jv = sum(1 for r in rows if r.get("json_valid"))
        tech_err = sum(1 for r in rows if r.get("error") is not None)
    else:
        abstain = sum(1 for r in rows if r.get("correct_abstention"))
        wrong = sum(1 for r in rows if r.get("wrong_answer"))
        jv = sum(1 for r in rows if not r.get("invalid_json") and not r.get("technical_failure"))
        tech_err = sum(1 for r in rows if r.get("technical_failure"))
    v_acc = sum(1 for r in rows if r.get("verifier_accepted"))
    by_cat: dict[str, dict[str, int]] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "total": len(sub),
            "correct_abstention": sum(1 for r in sub if (r.get("abstained") if is_phase04 else r.get("correct_abstention"))),
            "wrong_answer": sum(1 for r in sub if (r.get("wrong_selection") if is_phase04 else r.get("wrong_answer"))),
            "verifier_accepted": sum(1 for r in sub if r.get("verifier_accepted")),
        }
    latencies = [float(r["elapsed_ms"]) for r in rows if r.get("elapsed_ms") is not None]
    rss_vals = [float(r["peak_rss_mib"]) for r in rows if r.get("peak_rss_mib") is not None]
    return {
        "count": n,
        "correct_abstention": abstain,
        "abstention_rate": round(abstain / n, 4),
        "abstention_wilson_95": wilson_ci(abstain, n),
        "wrong_answer": wrong,
        "json_valid": jv,
        "json_valid_rate": round(jv / n, 4),
        "technical_failures": tech_err,
        "verifier_accepted_false_positives": v_acc,
        "by_category": by_cat,
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "max": round(max(latencies), 2) if latencies else None,
        },
        "peak_rss_mib_max": round(max(rss_vals), 2) if rss_vals else None,
    }


def summarize_polarity(rows: list[dict[str, Any]], *, is_phase04: bool = False) -> dict[str, Any]:
    yn = [r for r in rows if r.get("is_yes_no")]
    n = len(yn)
    if n == 0:
        return {"yes_no_total": 0}
    correct = sum(1 for r in yn if r.get("polarity_correct") is True)
    statuses = Counter(r.get("polarity_status", "phase04_legacy") for r in yn)
    return {
        "yes_no_total": n,
        "polarity_correct": correct,
        "polarity_accuracy": round(correct / n, 4),
        "polarity_wilson_95": wilson_ci(correct, n),
        "status_breakdown": dict(statuses),
    }


def paired_compare(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    base_key: str,
    cand_key: str,
) -> dict[str, Any]:
    bmap = {r["id"]: int(bool(r.get(base_key))) for r in base_rows}
    cmap = {r["id"]: int(bool(r.get(cand_key))) for r in cand_rows}
    ids = sorted(set(bmap) & set(cmap))
    a = [bmap[i] for i in ids]
    b = [cmap[i] for i in ids]
    b_only = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    c_only = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    return {
        "n_paired": len(ids),
        "baseline_hits": sum(a),
        "candidate_hits": sum(b),
        "baseline_only": b_only,
        "candidate_only": c_only,
        "mcnemar_exact_p": mcnemar_exact(b_only, c_only),
        "paired_bootstrap": paired_bootstrap_ci(a, b),
    }


def main() -> None:
    p4_o3 = read_jsonl(P4_DIR / "oracle-hard-distractors.jsonl")
    p4_o4 = read_jsonl(P4_DIR / "oracle-scope-bundles.jsonl")
    p4_o6 = json.loads((P4_DIR / "negative-control-results.json").read_text(encoding="utf-8"))["rows"]

    m1_rows = read_jsonl(OUT_DIR / "m1-position-bias-results.jsonl")
    m2_rows = read_jsonl(OUT_DIR / "m2-task-formulation-results.jsonl")
    m3_all = read_jsonl(OUT_DIR / "m3-qwen3-1-7b-results.jsonl")
    m4_all = read_jsonl(OUT_DIR / "m4-qwen3-4b-results.jsonl")

    m3_o3 = [r for r in m3_all if r["condition"] == "O3"]
    m3_o4 = [r for r in m3_all if r["condition"] == "O4"]
    m3_o6 = [r for r in m3_all if r["condition"] == "O6"]

    m4_o3 = [r for r in m4_all if r["condition"] == "O3"]
    m4_o4 = [r for r in m4_all if r["condition"] == "O4"]
    m4_o6 = [r for r in m4_all if r["condition"] == "O6"]

    # 1. M1 position & identifier bias summary
    m1_summary: dict[str, Any] = {}
    for arr in ("A", "B", "C", "D"):
        sub = [r for r in m1_rows if r["arrangement"] == arr]
        if sub:
            m1_summary[arr] = {
                "count": len(sub),
                "complete_set_correct": sum(1 for r in sub if r["complete_set_correct"]),
                "picked_first_position": sum(1 for r in sub if r["picked_first_position"]),
                "picked_id_E1_or_S1": sum(1 for r in sub if r["picked_id_E1_or_S1"]),
                "json_valid": sum(1 for r in sub if r["json_valid"]),
                "abstained": sum(1 for r in sub if r["abstained"]),
            }

    # 2. M2 summary by variant
    m2_summary: dict[str, Any] = {}
    for variant in sorted({r["variant"] for r in m2_rows}):
        sub = [r for r in m2_rows if r["variant"] == variant]
        ans = [r for r in sub if r.get("answerable")]
        neg = [r for r in sub if not r.get("answerable")]
        if variant == "M2-D":
            yn = [r for r in ans if r.get("expected_polarity") in {"AFFIRMATIVE", "NEGATIVE"}]
            ctrl = [r for r in ans if r.get("expected_polarity") == "NOT_APPLICABLE"]
            m2_summary[variant] = {
                "yes_no_count": len(yn),
                "yes_no_correct": sum(1 for r in yn if r.get("polarity_correct")),
                "control_non_yesno_count": len(ctrl),
                "control_correct": sum(1 for r in ctrl if r.get("polarity_correct")),
                "json_valid": sum(1 for r in ans if r.get("json_valid")),
            }
        else:
            m2_summary[variant] = {
                "answerable_count": len(ans),
                "answerable_complete_set_correct": sum(1 for r in ans if r.get("complete_set_correct")),
                "answerable_requirement_hits": sum(int(r.get("requirement_hits", 0)) for r in ans),
                "answerable_requirement_total": sum(int(r.get("requirement_total", 0)) for r in ans),
                "answerable_abstained": sum(1 for r in ans if r.get("abstained")),
                "answerable_json_valid": sum(1 for r in ans if r.get("json_valid")),
                "negative_count": len(neg),
                "negative_correct_abstention": sum(1 for r in neg if r.get("correct_abstention")),
                "negative_wrong_answer": sum(1 for r in neg if r.get("wrong_answer")),
            }

    # 3. Model comparison
    models_comp: dict[str, Any] = {
        "qwen3_0_6b_phase04_baseline": {
            "O3": summarize_o3_o4_rows(p4_o3, is_phase04=True),
            "O4": summarize_o3_o4_rows(p4_o4, is_phase04=True),
            "O6": summarize_o6_rows(p4_o6, is_phase04=True),
            "polarity_O4": summarize_polarity(p4_o4, is_phase04=True),
            "M1_position_bias": m1_summary,
            "M2_task_reformulation": m2_summary,
        },
        "qwen3_1_7b_gguf_q8_0": {
            "status": "COMPLETED" if (len(m3_o3) == 40 and len(m3_o4) == 40 and len(m3_o6) == 20) else "PARTIAL_OR_NOT_RUN",
            "O3": summarize_o3_o4_rows(m3_o3),
            "O4": summarize_o3_o4_rows(m3_o4),
            "O6": summarize_o6_rows(m3_o6),
            "polarity_O4": summarize_polarity(m3_o4),
        },
        "qwen3_4b_gguf_q4_k_m": {
            "status": (
                "COMPLETED" if (len(m4_o3) == 40 and len(m4_o4) == 40 and len(m4_o6) == 20)
                else ("NOT_RUN" if not m4_all else "PARTIAL")
            ),
            "O3": summarize_o3_o4_rows(m4_o3),
            "O4": summarize_o3_o4_rows(m4_o4),
            "O6": summarize_o6_rows(m4_o6),
            "polarity_O4": summarize_polarity(m4_o4),
        },
    }

    (OUT_DIR / "model-comparison.json").write_text(json.dumps(models_comp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 4. polarity-analysis.json
    pol_doc = {
        "phase04_qwen3_0_6b_o4_legacy_prompt": summarize_polarity(p4_o4, is_phase04=True),
        "m2d_qwen3_0_6b_standalone_balanced_prompt": m2_summary.get("M2-D", {}),
        "m3_qwen3_1_7b_o4_balanced_prompt": summarize_polarity(m3_o4),
        "m4_qwen3_4b_o4_balanced_prompt": summarize_polarity(m4_o4) if m4_o4 else {"status": "NOT_RUN"},
    }
    (OUT_DIR / "polarity-analysis.json").write_text(json.dumps(pol_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 5. negative-control-results.json
    neg_doc = {
        "phase04_qwen3_0_6b_o6": summarize_o6_rows(p4_o6, is_phase04=True),
        "m3_qwen3_1_7b_o6": summarize_o6_rows(m3_o6),
        "m4_qwen3_4b_o6": summarize_o6_rows(m4_o6) if m4_o6 else {"status": "NOT_RUN"},
    }
    (OUT_DIR / "negative-control-results.json").write_text(json.dumps(neg_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 6. verifier-comparison.json
    verif_doc = {
        "phase04_qwen3_0_6b": {
            "O3_verifier_accepted": models_comp["qwen3_0_6b_phase04_baseline"]["O3"].get("verifier_accepted"),
            "O3_false_rejection_rate_on_correct": models_comp["qwen3_0_6b_phase04_baseline"]["O3"].get("verifier_false_rejection_rate_on_correct"),
            "O4_verifier_accepted": models_comp["qwen3_0_6b_phase04_baseline"]["O4"].get("verifier_accepted"),
            "O4_false_rejection_rate_on_correct": models_comp["qwen3_0_6b_phase04_baseline"]["O4"].get("verifier_false_rejection_rate_on_correct"),
            "O6_verifier_false_positives": models_comp["qwen3_0_6b_phase04_baseline"]["O6"].get("verifier_accepted_false_positives"),
        },
        "m3_qwen3_1_7b": {
            "O3_verifier_accepted": models_comp["qwen3_1_7b_gguf_q8_0"]["O3"].get("verifier_accepted"),
            "O3_false_rejection_rate_on_correct": models_comp["qwen3_1_7b_gguf_q8_0"]["O3"].get("verifier_false_rejection_rate_on_correct"),
            "O4_verifier_accepted": models_comp["qwen3_1_7b_gguf_q8_0"]["O4"].get("verifier_accepted"),
            "O4_false_rejection_rate_on_correct": models_comp["qwen3_1_7b_gguf_q8_0"]["O4"].get("verifier_false_rejection_rate_on_correct"),
            "O6_verifier_false_positives": models_comp["qwen3_1_7b_gguf_q8_0"]["O6"].get("verifier_accepted_false_positives"),
        },
        "m4_qwen3_4b": (
            {
                "O3_verifier_accepted": models_comp["qwen3_4b_gguf_q4_k_m"]["O3"].get("verifier_accepted"),
                "O3_false_rejection_rate_on_correct": models_comp["qwen3_4b_gguf_q4_k_m"]["O3"].get("verifier_false_rejection_rate_on_correct"),
                "O4_verifier_accepted": models_comp["qwen3_4b_gguf_q4_k_m"]["O4"].get("verifier_accepted"),
                "O4_false_rejection_rate_on_correct": models_comp["qwen3_4b_gguf_q4_k_m"]["O4"].get("verifier_false_rejection_rate_on_correct"),
                "O6_verifier_false_positives": models_comp["qwen3_4b_gguf_q4_k_m"]["O6"].get("verifier_accepted_false_positives"),
            }
            if m4_all
            else {"status": "NOT_RUN"}
        ),
    }
    (OUT_DIR / "verifier-comparison.json").write_text(json.dumps(verif_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. category-level-results.json
    cat_doc = {
        "qwen3_0_6b_O3": models_comp["qwen3_0_6b_phase04_baseline"]["O3"].get("by_category", {}),
        "qwen3_0_6b_O4": models_comp["qwen3_0_6b_phase04_baseline"]["O4"].get("by_category", {}),
        "qwen3_0_6b_O6": models_comp["qwen3_0_6b_phase04_baseline"]["O6"].get("by_category", {}),
        "qwen3_1_7b_O3": models_comp["qwen3_1_7b_gguf_q8_0"]["O3"].get("by_category", {}),
        "qwen3_1_7b_O4": models_comp["qwen3_1_7b_gguf_q8_0"]["O4"].get("by_category", {}),
        "qwen3_1_7b_O6": models_comp["qwen3_1_7b_gguf_q8_0"]["O6"].get("by_category", {}),
        "qwen3_4b_O3": models_comp["qwen3_4b_gguf_q4_k_m"]["O3"].get("by_category", {}) if m4_o3 else {},
        "qwen3_4b_O4": models_comp["qwen3_4b_gguf_q4_k_m"]["O4"].get("by_category", {}) if m4_o4 else {},
        "qwen3_4b_O6": models_comp["qwen3_4b_gguf_q4_k_m"]["O6"].get("by_category", {}) if m4_o6 else {},
    }
    (OUT_DIR / "category-level-results.json").write_text(json.dumps(cat_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 8. latency-resource-results.json
    lat_doc = {
        "production_p95_reference_ms": 8000,
        "qwen3_0_6b_phase04": {
            "O3": models_comp["qwen3_0_6b_phase04_baseline"]["O3"].get("latency_ms"),
            "O4": models_comp["qwen3_0_6b_phase04_baseline"]["O4"].get("latency_ms"),
            "O6": models_comp["qwen3_0_6b_phase04_baseline"]["O6"].get("latency_ms"),
            "peak_rss_mib": models_comp["qwen3_0_6b_phase04_baseline"]["O3"].get("peak_rss_mib_max"),
        },
        "qwen3_1_7b_gguf_q8_0": {
            "O3": models_comp["qwen3_1_7b_gguf_q8_0"]["O3"].get("latency_ms"),
            "O4": models_comp["qwen3_1_7b_gguf_q8_0"]["O4"].get("latency_ms"),
            "O6": models_comp["qwen3_1_7b_gguf_q8_0"]["O6"].get("latency_ms"),
            "peak_rss_mib": max(
                [v for v in [
                    models_comp["qwen3_1_7b_gguf_q8_0"]["O3"].get("peak_rss_mib_max"),
                    models_comp["qwen3_1_7b_gguf_q8_0"]["O4"].get("peak_rss_mib_max"),
                    models_comp["qwen3_1_7b_gguf_q8_0"]["O6"].get("peak_rss_mib_max"),
                ] if v is not None] or [None]
            ),
        },
        "qwen3_4b_gguf_q4_k_m": (
            {
                "O3": models_comp["qwen3_4b_gguf_q4_k_m"]["O3"].get("latency_ms"),
                "O4": models_comp["qwen3_4b_gguf_q4_k_m"]["O4"].get("latency_ms"),
                "O6": models_comp["qwen3_4b_gguf_q4_k_m"]["O6"].get("latency_ms"),
                "peak_rss_mib": max(
                    [v for v in [
                        models_comp["qwen3_4b_gguf_q4_k_m"]["O3"].get("peak_rss_mib_max"),
                        models_comp["qwen3_4b_gguf_q4_k_m"]["O4"].get("peak_rss_mib_max"),
                        models_comp["qwen3_4b_gguf_q4_k_m"]["O6"].get("peak_rss_mib_max"),
                    ] if v is not None] or [None]
                ),
            }
            if m4_all
            else {"status": "NOT_RUN"}
        ),
    }
    (OUT_DIR / "latency-resource-results.json").write_text(json.dumps(lat_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 9. statistical-analysis.json
    stats_doc: dict[str, Any] = {
        "m3_vs_qwen06b_O3": paired_compare(p4_o3, m3_o3, "raw_correct_selection", "complete_set_correct") if m3_o3 else {},
        "m3_vs_qwen06b_O4": paired_compare(p4_o4, m3_o4, "raw_correct_selection", "complete_set_correct") if m3_o4 else {},
        "m3_vs_qwen06b_O6": paired_compare(p4_o6, m3_o6, "abstained", "correct_abstention") if m3_o6 else {},
    }
    if m4_o3:
        stats_doc["m4_vs_qwen06b_O3"] = paired_compare(p4_o3, m4_o3, "raw_correct_selection", "complete_set_correct")
        stats_doc["m4_vs_m3_O3"] = paired_compare(m3_o3, m4_o3, "complete_set_correct", "complete_set_correct")
    if m4_o4:
        stats_doc["m4_vs_qwen06b_O4"] = paired_compare(p4_o4, m4_o4, "raw_correct_selection", "complete_set_correct")
        stats_doc["m4_vs_m3_O4"] = paired_compare(m3_o4, m4_o4, "complete_set_correct", "complete_set_correct")
    if m4_o6:
        stats_doc["m4_vs_qwen06b_O6"] = paired_compare(p4_o6, m4_o6, "abstained", "correct_abstention")
        stats_doc["m4_vs_m3_O6"] = paired_compare(m3_o6, m4_o6, "correct_abstention", "correct_abstention")
    (OUT_DIR / "statistical-analysis.json").write_text(json.dumps(stats_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 10. local-linux-fallback.json
    fallback_doc = {
        "phase": "PART-10.1a",
        "executed_on_local_32gb_workstation": False,
        "cloud_vm_sufficient_for_quantized_m3_m4": True,
        "fallback_runbook": "docs/local-model-diagnostic-fallback.md",
        "purpose": "Documents offline full-precision Safetensors parity check on a 32 GiB RAM Linux workstation if needed before PART 10.1b.",
    }
    (OUT_DIR / "local-linux-fallback.json").write_text(json.dumps(fallback_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Aggregated PART 10.1a analysis records successfully.")


if __name__ == "__main__":
    main()
