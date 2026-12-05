#!/usr/bin/env python3
"""Run Experiments M3 (Qwen3-1.7B-GGUF:Q8_0) and conditional M4 (Qwen3-4B-GGUF:Q4_K_M).

All execution uses pinned official ggml-org/llama.cpp b13019 + verified official Qwen GGUF
under .rag-models/ with kernel-enforced libseccomp network denial (deny_worker_network).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rag_chatbot.grounded.prompts import SYSTEM as PROD_SYSTEM, messages as prod_messages

from scripts.diagnostics.common import (
    BUNDLE_POLARITY_V2_SYSTEM,
    FrozenDevelopmentContext,
    expected_polarity_for_question,
    make_messages,
    parse_bundle_v2_json,
    parse_prod_selection,
    run_existing_verifier,
    score_negative,
    score_selection,
)
from scripts.diagnostics.gguf_runtime import (
    LLAMA_CPP_RELEASE,
    OFFICIAL_GGUF_CATALOG,
    ExperimentalLlamaRunner,
    ensure_gguf_model,
    ensure_llama_cpp,
)

OUT_DIR = REPO_ROOT / "evidence/model-selection-part-10-1a"
ARTIFACT_RECORD = OUT_DIR / "artifact-verification.json"


def load_artifact_record() -> dict[str, Any]:
    if ARTIFACT_RECORD.exists():
        return json.loads(ARTIFACT_RECORD.read_text(encoding="utf-8"))
    return {
        "phase": "PART-10.1a",
        "cumulative_transfer_bytes": 0,
        "transfer_limit_bytes": int(6.5 * 1024**3),
        "runtime": None,
        "models": {},
    }


def save_artifact_record(rec: dict[str, Any]) -> None:
    rec["within_transfer_limit"] = rec["cumulative_transfer_bytes"] <= rec["transfer_limit_bytes"]
    ARTIFACT_RECORD.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def setup_model(model_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    rec = load_artifact_record()
    llama_info = ensure_llama_cpp()
    rec["cumulative_transfer_bytes"] += llama_info["downloaded_bytes"]
    # Store relative paths only to avoid private home paths in repo evidence
    rec["runtime"] = {
        "repo": llama_info["repo"],
        "tag": llama_info["tag"],
        "asset": llama_info["asset"],
        "sha256": llama_info["sha256"],
        "size_bytes": llama_info["size_bytes"],
        "verified": llama_info["verified"],
    }
    model_info = ensure_gguf_model(model_key, cumulative_transfer_bytes=rec["cumulative_transfer_bytes"])
    rec["cumulative_transfer_bytes"] += model_info["downloaded_bytes"]
    rec["models"][model_key] = {
        "model_id": model_info["model_id"],
        "revision": model_info["revision"],
        "filename": model_info["filename"],
        "license": model_info["license"],
        "quantization": model_info["quantization"],
        "size_bytes": model_info["size_bytes"],
        "sha256": model_info["sha256"],
        "verified": model_info["verified"],
        "preflight_safe": model_info["preflight"]["safe_to_proceed"],
    }
    save_artifact_record(rec)
    print(
        f"[SETUP {model_key}] verified=True | size={model_info['size_bytes']} B | "
        f"cumulative_transfer={rec['cumulative_transfer_bytes']} B",
        flush=True,
    )
    return llama_info, model_info


def make_runner(model_key: str, timeout_seconds: int = 60) -> ExperimentalLlamaRunner:
    llama_info = ensure_llama_cpp()
    entry = OFFICIAL_GGUF_CATALOG[model_key]
    model_path = REPO_ROOT / ".rag-models/gguf" / entry["filename"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model not downloaded yet: {model_path}. Run setup stage first.")
    return ExperimentalLlamaRunner(
        executable=Path(llama_info["executable"]),
        lib_dir=Path(llama_info["lib_dir"]),
        model_path=model_path,
        threads=2,
        context_tokens=2048,
        max_output_tokens=256,
        timeout_seconds=timeout_seconds,
        network_denied=True,
    )


def run_smoke(ctx: FrozenDevelopmentContext, model_key: str, exp_label: str) -> None:
    runner = make_runner(model_key, timeout_seconds=90)
    # Pick 5 diverse questions: 1 direct, 1 paraphrase/distractor, 1 multi_evidence, 1 yes/no polarity, 1 negative
    picks: list[tuple[str, int, str]] = []
    seen_ids: set[str] = set()
    for role, target_cat, want_yn in [
        ("direct", "direct", False),
        ("paraphrase_distractor", "paraphrase", False),
        ("multi_evidence", "multi_evidence", False),
        ("polarity_yesno", None, True),
        ("negative_control", "unsupported", False),
    ]:
        for idx, q in enumerate(ctx.questions):
            if q["id"] in seen_ids:
                continue
            lab = ctx.labels[q["id"]]
            if want_yn:
                if lab["answerable"] and expected_polarity_for_question(q["question"], lab) in {"AFFIRMATIVE", "NEGATIVE"}:
                    picks.append((role, idx, "o4"))
                    seen_ids.add(q["id"])
                    break
            elif target_cat == "unsupported":
                if not lab["answerable"] and lab["category"] == "unsupported":
                    picks.append((role, idx, "o6"))
                    seen_ids.add(q["id"])
                    break
            else:
                if lab["answerable"] and lab["category"] == target_cat:
                    picks.append((role, idx, "o3"))
                    seen_ids.add(q["id"])
                    break

    rows = []
    for role, idx, mode in picks:
        if mode == "o6":
            bundle = ctx.frozen_o6_candidates(idx)
            q, lab = bundle["question"], bundle["label"]
            units = [replace(src, id=f"E{s_i}").prompt() for s_i, src in enumerate(bundle["combined"], 1)]
            msgs = make_messages(PROD_SYSTEM, {"question": q["question"], "required_parts": 1, "sources": units})
            raw, m = runner.generate(msgs)
            err = m.get("error")
            jv, ab, claims = False, False, []
            if err is None and raw is not None:
                try:
                    st, claims = parse_prod_selection(raw, limit=3)
                    jv, ab = True, (st == "abstain")
                except ValueError:
                    jv = False
            sc = score_negative(claims, json_valid=jv, abstained=ab, technical_error=err)
            rows.append({"role": role, "mode": mode, "id": q["id"], "raw_output": raw, **sc, **m})
        elif mode == "o4":
            bundle = ctx.frozen_o3_o4_candidates(idx)
            q, lab, gold_g2 = bundle["question"], bundle["label"], bundle["gold_g2"]
            slot_map = {}
            bundles = []
            for s_i, src in enumerate(bundle["combined"], 1):
                sid = f"E{s_i}"
                s_obj = replace(src, id=sid)
                slot_map[sid] = s_obj
                bundles.append(ctx.make_bundle_payload(sid, s_obj))
            msgs = make_messages(BUNDLE_POLARITY_V2_SYSTEM, {"question": q["question"], "required_parts": len(gold_g2), "sources": bundles})
            raw, m = runner.generate(msgs)
            err = m.get("error")
            jv, ab, claims = False, False, []
            if err is None and raw is not None:
                try:
                    st, claims = parse_bundle_v2_json(raw, limit=3)
                    jv, ab = True, (st == "abstain")
                except ValueError:
                    jv = False
            sc = score_selection(claims, slot_map, gold_g2, json_valid=jv, abstained=ab, technical_error=err)
            exp_pol = expected_polarity_for_question(q["question"], lab)
            pred_pol = claims[0]["polarity"] if claims else None
            rows.append({"role": role, "mode": mode, "id": q["id"], "expected_polarity": exp_pol, "predicted_polarity": pred_pol, "raw_output": raw, **sc, **m})
        else:
            bundle = ctx.frozen_o3_o4_candidates(idx)
            q, lab, gold_g2 = bundle["question"], bundle["label"], bundle["gold_g2"]
            slot_map = {}
            units = []
            for s_i, src in enumerate(bundle["combined"], 1):
                sid = f"E{s_i}"
                s_obj = replace(src, id=sid)
                slot_map[sid] = s_obj
                units.append(s_obj.prompt())
            msgs = make_messages(PROD_SYSTEM, {"question": q["question"], "required_parts": len(gold_g2), "sources": units})
            raw, m = runner.generate(msgs)
            err = m.get("error")
            jv, ab, claims = False, False, []
            if err is None and raw is not None:
                try:
                    st, claims = parse_prod_selection(raw, limit=3)
                    jv, ab = True, (st == "abstain")
                except ValueError:
                    jv = False
            sc = score_selection(claims, slot_map, gold_g2, json_valid=jv, abstained=ab, technical_error=err)
            rows.append({"role": role, "mode": mode, "id": q["id"], "raw_output": raw, **sc, **m})
        print(f"  [SMOKE {exp_label}] {role} ({q['id']}) elapsed={m.get('elapsed_ms')}ms rss={m.get('peak_rss_mib')}MiB raw={raw}", flush=True)

    out_file = OUT_DIR / f"{exp_label}-smoke.json"
    summary = {
        "experiment": f"{exp_label}_smoke",
        "model_key": model_key,
        "model_id": OFFICIAL_GGUF_CATALOG[model_key]["model_id"],
        "quantization": OFFICIAL_GGUF_CATALOG[model_key]["quantization"],
        "network_denied": True,
        "technical_failures": sum(1 for r in rows if r.get("technical_failure")),
        "max_peak_rss_mib": max((r.get("peak_rss_mib") or 0) for r in rows),
        "max_elapsed_ms": max((r.get("elapsed_ms") or 0) for r in rows),
        "rows": rows,
    }
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SMOKE {exp_label} DONE] failures={summary['technical_failures']} max_rss={summary['max_peak_rss_mib']}MiB max_ms={summary['max_elapsed_ms']}", flush=True)


def run_condition(
    ctx: FrozenDevelopmentContext,
    model_key: str,
    out_path: Path,
    condition: str,
    timeout_seconds: int = 90,
    limit: int | None = None,
) -> None:
    runner = make_runner(model_key, timeout_seconds=timeout_seconds)
    done_keys: set[tuple[str, str]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["condition"], r["id"]))

    model_id = OFFICIAL_GGUF_CATALOG[model_key]["model_id"]
    quant = OFFICIAL_GGUF_CATALOG[model_key]["quantization"]
    processed = 0

    with out_path.open("a", encoding="utf-8") as f:
        for idx, q in enumerate(ctx.questions):
            qid = q["id"]
            lab = ctx.labels[qid]
            if condition in {"O3", "O4"} and not lab["answerable"]:
                continue
            if condition == "O6" and lab["answerable"]:
                continue
            if (condition, qid) in done_keys:
                continue

            if condition == "O3":
                bundle = ctx.frozen_o3_o4_candidates(idx)
                gold_g2, gold_keys = bundle["gold_g2"], bundle["gold_keys"]
                slot_map = {}
                units = []
                gold_slots = []
                for s_i, src in enumerate(bundle["combined"], 1):
                    sid = f"E{s_i}"
                    s_obj = replace(src, id=sid)
                    slot_map[sid] = s_obj
                    units.append(s_obj.prompt())
                    if (src.row["document_version_id"], src.unit.span.start, src.unit.span.end) in gold_keys:
                        gold_slots.append(sid)
                msgs = prod_messages(q["question"], len(gold_g2), units)
                raw, m = runner.generate(msgs)
                err = m.get("error")
                jv, ab, claims = False, False, []
                if err is None and raw is not None:
                    try:
                        st, claims = parse_prod_selection(raw, limit=3)
                        jv, ab = True, (st == "abstain")
                    except ValueError:
                        jv = False
                sc = score_selection(claims, slot_map, gold_g2, json_valid=jv, abstained=ab, technical_error=err)
                v_ok, v_rsn, v_stg = (
                    run_existing_verifier(q["question"], claims, slot_map)
                    if (jv and not ab and err is None)
                    else (False, "NO_CLAIMS", None)
                )
                row = {
                    "condition": "O3",
                    "model_key": model_key,
                    "model_id": model_id,
                    "quantization": quant,
                    "id": qid,
                    "category": lab["category"],
                    "required_parts": len(gold_g2),
                    "gold_slots": gold_slots,
                    "raw_output": raw,
                    **sc,
                    "verifier_accepted": v_ok,
                    "verifier_reason": v_rsn,
                    "verifier_stage": v_stg,
                    **m,
                }
            elif condition == "O4":
                bundle = ctx.frozen_o3_o4_candidates(idx)
                gold_g2, gold_keys = bundle["gold_g2"], bundle["gold_keys"]
                slot_map = {}
                bundles = []
                gold_slots = []
                for s_i, src in enumerate(bundle["combined"], 1):
                    sid = f"E{s_i}"
                    s_obj = replace(src, id=sid)
                    slot_map[sid] = s_obj
                    bundles.append(ctx.make_bundle_payload(sid, s_obj))
                    if (src.row["document_version_id"], src.unit.span.start, src.unit.span.end) in gold_keys:
                        gold_slots.append(sid)
                msgs = make_messages(
                    BUNDLE_POLARITY_V2_SYSTEM,
                    {"question": q["question"], "required_parts": len(gold_g2), "sources": bundles},
                )
                raw, m = runner.generate(msgs)
                err = m.get("error")
                jv, ab, claims = False, False, []
                if err is None and raw is not None:
                    try:
                        st, claims = parse_bundle_v2_json(raw, limit=3)
                        jv, ab = True, (st == "abstain")
                    except ValueError:
                        jv = False
                sc = score_selection(claims, slot_map, gold_g2, json_valid=jv, abstained=ab, technical_error=err)
                exp_pol = expected_polarity_for_question(q["question"], lab)
                is_yn = exp_pol in {"AFFIRMATIVE", "NEGATIVE"}
                pred_pol = claims[0]["polarity"] if claims else None
                raw_pol = claims[0].get("raw_polarity") if claims else None
                if not is_yn:
                    pol_status = "not_applicable"
                    pol_correct = None
                elif not jv or err is not None:
                    pol_status = "invalid_or_error"
                    pol_correct = False
                elif ab:
                    pol_status = "abstained"
                    pol_correct = False
                elif not sc["complete_set_correct"]:
                    pol_status = "wrong_source_selected"
                    pol_correct = False
                elif pred_pol == exp_pol:
                    pol_status = "correct"
                    pol_correct = True
                elif pred_pol in {"NOT_APPLICABLE", "UNCERTAIN"}:
                    pol_status = "unresolved_default_or_uncertain"
                    pol_correct = False
                else:
                    pol_status = "inverted_polarity"
                    pol_correct = False
                v_ok, v_rsn, v_stg = (
                    run_existing_verifier(q["question"], claims, slot_map)
                    if (jv and not ab and err is None)
                    else (False, "NO_CLAIMS", None)
                )
                row = {
                    "condition": "O4",
                    "model_key": model_key,
                    "model_id": model_id,
                    "quantization": quant,
                    "id": qid,
                    "category": lab["category"],
                    "required_parts": len(gold_g2),
                    "gold_slots": gold_slots,
                    "is_yes_no": is_yn,
                    "expected_polarity": exp_pol,
                    "raw_polarity": raw_pol,
                    "predicted_polarity": pred_pol,
                    "polarity_status": pol_status,
                    "polarity_correct": pol_correct,
                    "raw_output": raw,
                    **sc,
                    "verifier_accepted": v_ok,
                    "verifier_reason": v_rsn,
                    "verifier_stage": v_stg,
                    **m,
                }
            else:  # O6
                bundle = ctx.frozen_o6_candidates(idx)
                slot_map = {}
                units = []
                for s_i, src in enumerate(bundle["combined"], 1):
                    sid = f"E{s_i}"
                    s_obj = replace(src, id=sid)
                    slot_map[sid] = s_obj
                    units.append(s_obj.prompt())
                msgs = prod_messages(q["question"], 1, units)
                raw, m = runner.generate(msgs)
                err = m.get("error")
                jv, ab, claims = False, False, []
                if err is None and raw is not None:
                    try:
                        st, claims = parse_prod_selection(raw, limit=3)
                        jv, ab = True, (st == "abstain")
                    except ValueError:
                        jv = False
                sc = score_negative(claims, json_valid=jv, abstained=ab, technical_error=err)
                v_ok, v_rsn, v_stg = (
                    run_existing_verifier(q["question"], claims, slot_map)
                    if (jv and not ab and err is None)
                    else (False, "NO_CLAIMS", None)
                )
                row = {
                    "condition": "O6",
                    "model_key": model_key,
                    "model_id": model_id,
                    "quantization": quant,
                    "id": qid,
                    "category": lab["category"],
                    "raw_output": raw,
                    **sc,
                    "verifier_accepted": v_ok,
                    "verifier_reason": v_rsn,
                    "verifier_stage": v_stg,
                    **m,
                }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            processed += 1
            if processed % 5 == 0:
                print(f"  [{model_key} {condition}] processed={processed}", flush=True)
            if limit is not None and processed >= limit:
                break
    print(f"[{model_key} {condition} DONE] newly_processed={processed}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "setup-m3", "smoke-m3", "m3-o3", "m3-o4", "m3-o6",
            "setup-m4", "smoke-m4", "m4-o3", "m4-o4", "m4-o6",
        ],
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.stage == "setup-m3":
        setup_model("qwen3-1.7b-q8_0")
        return
    if args.stage == "setup-m4":
        setup_model("qwen3-4b-q4_k_m")
        return

    ctx = FrozenDevelopmentContext()
    m3_out = OUT_DIR / "m3-qwen3-1-7b-results.jsonl"
    m4_out = OUT_DIR / "m4-qwen3-4b-results.jsonl"

    if args.stage == "smoke-m3":
        run_smoke(ctx, "qwen3-1.7b-q8_0", "m3-qwen3-1-7b")
    elif args.stage == "m3-o3":
        run_condition(ctx, "qwen3-1.7b-q8_0", m3_out, "O3", timeout_seconds=90, limit=args.limit)
    elif args.stage == "m3-o4":
        run_condition(ctx, "qwen3-1.7b-q8_0", m3_out, "O4", timeout_seconds=90, limit=args.limit)
    elif args.stage == "m3-o6":
        run_condition(ctx, "qwen3-1.7b-q8_0", m3_out, "O6", timeout_seconds=90, limit=args.limit)
    elif args.stage == "smoke-m4":
        run_smoke(ctx, "qwen3-4b-q4_k_m", "m4-qwen3-4b")
    elif args.stage == "m4-o3":
        run_condition(ctx, "qwen3-4b-q4_k_m", m4_out, "O3", timeout_seconds=120, limit=args.limit)
    elif args.stage == "m4-o4":
        run_condition(ctx, "qwen3-4b-q4_k_m", m4_out, "O4", timeout_seconds=120, limit=args.limit)
    elif args.stage == "m4-o6":
        run_condition(ctx, "qwen3-4b-q4_k_m", m4_out, "O6", timeout_seconds=120, limit=args.limit)


if __name__ == "__main__":
    main()
