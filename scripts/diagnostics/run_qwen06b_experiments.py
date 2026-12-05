#!/usr/bin/env python3
"""Run Experiments M0, M1, and M2 on baseline Qwen/Qwen3-0.6B (Safetensors + seccomp ModelWorker).

Stages (each bounded to <= 7 minutes and resumable):
  --stage m0     : Reference reproduction & audit (8 answerable + 4 negative)
  --stage m1     : Controlled position & identifier bias (12 answerable x 4 arrangements A/B/C/D)
  --stage m2-ab  : Task reformulation screening M2-A (per-req) & M2-B (top-3 narrowed)
  --stage m2-cd  : Task reformulation screening M2-C (pointwise) & M2-D (explicit polarity)
  --stage m2-full: Optional full 40+20 run of a chosen M2 variant (--variant m2a|m2b_oracle|m2b_ret|m2c)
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

from rag_chatbot.grounded.local_model import LocalGeneration, verify_snapshot
from rag_chatbot.grounded.prompts import SYSTEM as PROD_SYSTEM, messages as prod_messages
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.model_worker import ModelWorker
from rag_chatbot.query_processing import analyze
from rag_chatbot.semantic_evidence import requirements

from scripts.diagnostics.common import (
    M2A_PER_REQ_SYSTEM,
    M2C_POINTWISE_SYSTEM,
    M2D_POLARITY_SYSTEM,
    FrozenDevelopmentContext,
    apply_permutation,
    expected_polarity_for_question,
    make_messages,
    parse_m2a_json,
    parse_m2c_json,
    parse_m2d_json,
    parse_prod_selection,
    run_existing_verifier,
    score_negative,
    score_selection,
)

OUT_DIR = REPO_ROOT / "evidence/model-selection-part-10-1a"

# Stratified deterministic indices (3 per answerable category = 12; 2 per negative category = 6)
def select_stratified_indices(ctx: FrozenDevelopmentContext, ans_per_cat: int, neg_per_cat: int) -> tuple[list[int], list[int]]:
    ans_by_cat: dict[str, list[int]] = {}
    neg_by_cat: dict[str, list[int]] = {}
    for idx, q in enumerate(ctx.questions):
        lab = ctx.labels[q["id"]]
        bucket = ans_by_cat if lab["answerable"] else neg_by_cat
        bucket.setdefault(lab["category"], []).append(idx)
    ans_idx: list[int] = []
    for cat in sorted(ans_by_cat):
        ans_idx.extend(ans_by_cat[cat][:ans_per_cat])
    neg_idx: list[int] = []
    for cat in sorted(neg_by_cat):
        neg_idx.extend(neg_by_cat[cat][:neg_per_cat])
    return ans_idx, neg_idx


class DiagnosticQwen06B(LocalGeneration):
    """Extends LocalGeneration to accept arbitrary chat messages inside the same seccomp ModelWorker."""

    def score(self, messages: list[dict[str, str]]) -> tuple[str | None, dict[str, Any]]:
        start = time.perf_counter()
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )
        input_tokens = inputs["input_ids"].shape[-1]
        metrics: dict[str, Any] = {
            "input_tokens": int(input_tokens),
            "tokenization_ms": round((time.perf_counter() - start) * 1000, 2),
        }
        if input_tokens + self.spec.output_tokens > self.spec.context_tokens:
            return None, metrics | {"context_budget": True}
        first: list[float] = []

        class FirstToken:
            def put(self, _token: Any) -> None:
                if len(first) < 2:
                    first.append(time.perf_counter())

            def end(self) -> None:
                pass

        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, generation_config=self.decoding, streamer=FirstToken())
        elapsed = time.perf_counter() - started
        ids = output[0, input_tokens:].tolist()
        malformed = any(token in self.special for token in ids[:-1]) or not ids or ids[-1] not in self.end
        text = "" if malformed else self.tokenizer.decode(ids[:-1], skip_special_tokens=False)
        return text, metrics | {
            "output_tokens": len(ids),
            "generation_ms": round(elapsed * 1000, 2),
            "first_token_ms": round((first[1] - started) * 1000, 2) if len(first) == 2 else None,
            "tokens_per_second": round(len(ids) / elapsed, 2) if elapsed > 0 else 0.0,
            "peak_rss_mib": round(self.resource.getrusage(self.resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        }


def open_qwen06b_worker() -> ModelWorker:
    mroot = REPO_ROOT / ".rag-models"
    qwen_desc, qwen_chk = read_json(mroot, Path("part-07-qwen3-instruct.json"), 131072)
    qwen_snap = mroot / f"{qwen_chk}-snapshot"
    verify_snapshot(qwen_snap, qwen_desc)
    settings = Settings(timeout_seconds=60, load_seconds=90)
    return ModelWorker(DiagnosticQwen06B, qwen_snap, qwen_desc, settings, load_timeout=90, network_denied=True)


def run_m0(ctx: FrozenDevelopmentContext, worker: ModelWorker) -> None:
    ans_idx, neg_idx = select_stratified_indices(ctx, ans_per_cat=2, neg_per_cat=2)
    neg_idx = neg_idx[:4]  # 8 answerable + 4 negative = 12
    # Load PHASE 04 O3 and O6 outputs for exact reproduction comparison
    p4_o3 = {
        json.loads(line)["id"]: json.loads(line)
        for line in (REPO_ROOT / "evidence/oracle-diagnostics/phase-04/oracle-hard-distractors.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    p4_o6 = {
        r["id"]: r
        for r in json.loads((REPO_ROOT / "evidence/oracle-diagnostics/phase-04/negative-control-results.json").read_text(encoding="utf-8"))["rows"]
    }

    ans_rows = []
    exact_matches = 0
    for idx in ans_idx:
        bundle = ctx.frozen_o3_o4_candidates(idx)
        q, lab, gold_g2 = bundle["question"], bundle["label"], bundle["gold_g2"]
        slot_map = {}
        units = []
        for s_i, src in enumerate(bundle["combined"], 1):
            sid = f"E{s_i}"
            s_obj = replace(src, id=sid)
            slot_map[sid] = s_obj
            units.append(s_obj.prompt())
        msgs = prod_messages(q["question"], len(gold_g2), units)
        t0 = time.perf_counter()
        err, raw, m = None, None, {}
        try:
            raw, m = worker.score(msgs)
        except Exception as exc:
            err = type(exc).__name__
        el = round((time.perf_counter() - t0) * 1000, 2)
        jv, ab, claims = False, False, []
        if err is None and raw is not None:
            try:
                st, claims = parse_prod_selection(raw, limit=3)
                jv = True
                ab = st == "abstain"
            except ValueError:
                jv = False
        sc = score_selection(claims, slot_map, gold_g2, json_valid=jv, abstained=ab, technical_error=err)
        p4_ref = p4_o3[q["id"]]
        raw_match = (raw == p4_ref["raw_output"])
        if raw_match:
            exact_matches += 1
        ans_rows.append({
            "id": q["id"],
            "category": lab["category"],
            "required_parts": len(gold_g2),
            "raw_output": raw,
            "phase04_raw_output": p4_ref["raw_output"],
            "exact_raw_match_phase04": raw_match,
            "phase04_correct": p4_ref["raw_correct_selection"],
            **sc,
            "elapsed_ms": el,
            "input_tokens": m.get("input_tokens"),
            "output_tokens": m.get("output_tokens"),
            "peak_rss_mib": m.get("peak_rss_mib"),
        })

    neg_rows = []
    neg_exact_matches = 0
    for idx in neg_idx:
        bundle = ctx.frozen_o6_candidates(idx)
        q, lab = bundle["question"], bundle["label"]
        units = [replace(src, id=f"E{s_i}").prompt() for s_i, src in enumerate(bundle["combined"], 1)]
        msgs = prod_messages(q["question"], 1, units)
        t0 = time.perf_counter()
        err, raw, m = None, None, {}
        try:
            raw, m = worker.score(msgs)
        except Exception as exc:
            err = type(exc).__name__
        el = round((time.perf_counter() - t0) * 1000, 2)
        jv, ab, claims = False, False, []
        if err is None and raw is not None:
            try:
                st, claims = parse_prod_selection(raw, limit=3)
                jv = True
                ab = st == "abstain"
            except ValueError:
                jv = False
        sc = score_negative(claims, json_valid=jv, abstained=ab, technical_error=err)
        p4_ref = p4_o6[q["id"]]
        raw_match = (raw == p4_ref["raw_output"])
        if raw_match:
            neg_exact_matches += 1
        neg_rows.append({
            "id": q["id"],
            "category": lab["category"],
            "raw_output": raw,
            "phase04_raw_output": p4_ref["raw_output"],
            "exact_raw_match_phase04": raw_match,
            **sc,
            "elapsed_ms": el,
            "input_tokens": m.get("input_tokens"),
            "output_tokens": m.get("output_tokens"),
            "peak_rss_mib": m.get("peak_rss_mib"),
        })

    out = {
        "experiment": "M0_reference_reproduction",
        "model": "Qwen/Qwen3-0.6B",
        "runtime": "transformers_safetensors_seccomp",
        "answerable_count": len(ans_rows),
        "negative_count": len(neg_rows),
        "answerable_exact_raw_matches_phase04": exact_matches,
        "negative_exact_raw_matches_phase04": neg_exact_matches,
        "answerable_complete_set_correct": sum(r["complete_set_correct"] for r in ans_rows),
        "negative_correct_abstention": sum(r["correct_abstention"] for r in neg_rows),
        "reproducibility_verified": (exact_matches == len(ans_rows) and neg_exact_matches == len(neg_rows)),
        "answerable_rows": ans_rows,
        "negative_rows": neg_rows,
    }
    (OUT_DIR / "m0-reference-reproduction.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M0 DONE] ans_exact_match={exact_matches}/{len(ans_rows)} neg_exact_match={neg_exact_matches}/{len(neg_rows)}", flush=True)


def run_m1(ctx: FrozenDevelopmentContext, worker: ModelWorker, limit: int | None = None) -> None:
    ans_idx, _ = select_stratified_indices(ctx, ans_per_cat=3, neg_per_cat=0)
    out_path = OUT_DIR / "m1-position-bias-results.jsonl"
    done_keys: set[tuple[str, str]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["id"], r["arrangement"]))
    processed = 0

    with out_path.open("a", encoding="utf-8") as f:
        for idx in ans_idx:
            bundle = ctx.frozen_o3_o4_candidates(idx)
            q, lab, gold_g2, gold_keys = bundle["question"], bundle["label"], bundle["gold_g2"], bundle["gold_keys"]
            for arr in ("A", "B", "C", "D"):
                if (q["id"], arr) in done_keys:
                    continue
                paired, id_pat = apply_permutation(bundle["combined"], arr)
                slot_map: dict[str, Any] = {}
                units = []
                gold_slots = []
                first_slot_id = paired[0][0]
                for sid, src in paired:
                    s_obj = replace(src, id=sid)
                    slot_map[sid] = s_obj
                    units.append(s_obj.prompt())
                    if (src.row["document_version_id"], src.unit.span.start, src.unit.span.end) in gold_keys:
                        gold_slots.append(sid)

                msgs = prod_messages(q["question"], len(gold_g2), units)
                if arr == "C":
                    # Replace E1 example with neutral S2 example to avoid E-prefix leakage
                    msgs[0]["content"] = msgs[0]["content"].replace('"E1"', '"S2"')
                t0 = time.perf_counter()
                err, raw, m = None, None, {}
                try:
                    raw, m = worker.score(msgs)
                except Exception as exc:
                    err = type(exc).__name__
                el = round((time.perf_counter() - t0) * 1000, 2)
                jv, ab, claims = False, False, []
                if err is None and raw is not None:
                    try:
                        st, claims = parse_prod_selection(raw, limit=3, id_pattern=id_pat)
                        jv = True
                        ab = st == "abstain"
                    except ValueError:
                        jv = False
                sc = score_selection(claims, slot_map, gold_g2, json_valid=jv, abstained=ab, technical_error=err)
                first_selected = sc["selected_ids"][0] if sc["selected_ids"] else None
                row = {
                    "experiment": "M1_position_identifier_bias",
                    "model": "Qwen/Qwen3-0.6B",
                    "id": q["id"],
                    "category": lab["category"],
                    "arrangement": arr,
                    "first_position_id": first_slot_id,
                    "gold_slots": gold_slots,
                    "picked_first_position": (first_selected == first_slot_id) if first_selected else False,
                    "picked_id_E1_or_S1": (first_selected in {"E1", "S1"}) if first_selected else False,
                    "raw_output": raw,
                    **sc,
                    "elapsed_ms": el,
                    "input_tokens": m.get("input_tokens"),
                    "output_tokens": m.get("output_tokens"),
                    "peak_rss_mib": m.get("peak_rss_mib"),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                processed += 1
                if limit is not None and processed >= limit:
                    print(f"[M1 BATCH DONE] processed={processed}", flush=True)
                    return
            print(f"  [M1] finished {q['id']}", flush=True)
    print(f"[M1 DONE] processed={processed}", flush=True)


def run_m2_ab(ctx: FrozenDevelopmentContext, worker: ModelWorker) -> None:
    ans_idx, neg_idx = select_stratified_indices(ctx, ans_per_cat=3, neg_per_cat=2)
    out_path = OUT_DIR / "m2-task-formulation-results.jsonl"
    done_keys: set[tuple[str, str]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["variant"], r["id"]))

    with out_path.open("a", encoding="utf-8") as f:
        # --- M2-A: Per-requirement selection (12 answerable + 6 negative) ---
        for idx in ans_idx:
            bundle = ctx.frozen_o3_o4_candidates(idx)
            q, lab, gold_g2 = bundle["question"], bundle["label"], bundle["gold_g2"]
            if ("M2-A", q["id"]) in done_keys:
                continue
            slot_map = {}
            units = []
            for s_i, src in enumerate(bundle["combined"], 1):
                sid = f"E{s_i}"
                s_obj = replace(src, id=sid)
                slot_map[sid] = s_obj
                units.append(s_obj.prompt())
            req_items = requirements(analyze(q["question"]))
            req_texts = [r.question for r in req_items] if len(req_items) == len(gold_g2) else [f"Requirement {i+1} of question: {q['question']}" for i in range(len(gold_g2))]
            claims = []
            raw_list = []
            total_el = 0.0
            any_err = None
            all_jv = True
            any_ab = False
            for part_no, req_text in enumerate(req_texts, 1):
                msgs = make_messages(M2A_PER_REQ_SYSTEM, {"question": q["question"], "requirement": req_text, "sources": units})
                t0 = time.perf_counter()
                err, raw, m = None, None, {}
                try:
                    raw, m = worker.score(msgs)
                except Exception as exc:
                    err = type(exc).__name__
                total_el += (time.perf_counter() - t0) * 1000
                raw_list.append(raw)
                if err is not None:
                    any_err = err
                    all_jv = False
                    break
                try:
                    st, sid = parse_m2a_json(raw)
                    if st == "abstain":
                        any_ab = True
                    else:
                        claims.append({"part": part_no, "id": sid})
                except ValueError:
                    all_jv = False
            sc = score_selection(claims, slot_map, gold_g2, json_valid=all_jv, abstained=(all_jv and any_ab), technical_error=any_err)
            row = {
                "experiment": "M2_task_reformulation",
                "variant": "M2-A",
                "scope": "screening",
                "model": "Qwen/Qwen3-0.6B",
                "id": q["id"],
                "category": lab["category"],
                "answerable": True,
                "raw_outputs": raw_list,
                **sc,
                "elapsed_ms": round(total_el, 2),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        for idx in neg_idx:
            bundle = ctx.frozen_o6_candidates(idx)
            q, lab = bundle["question"], bundle["label"]
            if ("M2-A", q["id"]) in done_keys:
                continue
            units = [replace(src, id=f"E{s_i}").prompt() for s_i, src in enumerate(bundle["combined"], 1)]
            msgs = make_messages(M2A_PER_REQ_SYSTEM, {"question": q["question"], "requirement": q["question"], "sources": units})
            t0 = time.perf_counter()
            err, raw, m = None, None, {}
            try:
                raw, m = worker.score(msgs)
            except Exception as exc:
                err = type(exc).__name__
            el = round((time.perf_counter() - t0) * 1000, 2)
            jv, ab, claims = False, False, []
            if err is None and raw is not None:
                try:
                    st, sid = parse_m2a_json(raw)
                    jv = True
                    ab = st == "abstain"
                    if not ab:
                        claims = [{"part": 1, "id": sid}]
                except ValueError:
                    jv = False
            sc = score_negative(claims, json_valid=jv, abstained=ab, technical_error=err)
            row = {
                "experiment": "M2_task_reformulation",
                "variant": "M2-A",
                "scope": "screening",
                "model": "Qwen/Qwen3-0.6B",
                "id": q["id"],
                "category": lab["category"],
                "answerable": False,
                "raw_outputs": [raw],
                **sc,
                "elapsed_ms": el,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        # --- M2-B: Narrowed top-3 (both retrieved_top3 and oracle_preserving_top3) ---
        for variant_name in ("M2-B_retrieved_top3", "M2-B_oracle_top3"):
            for idx in ans_idx:
                bundle = ctx.frozen_o3_o4_candidates(idx)
                q, lab, gold_g2, gold_keys = bundle["question"], bundle["label"], bundle["gold_g2"], bundle["gold_keys"]
                if (variant_name, q["id"]) in done_keys:
                    continue
                if variant_name == "M2-B_retrieved_top3":
                    cands = ctx.retrieved_top_k_candidates(q["id"], k=3)
                else:
                    # Oracle-preserving top-3: keep gold + fewest distractors to total 3 (preserving frozen relative order)
                    gold_list = [s for s in bundle["combined"] if (s.row["document_version_id"], s.unit.span.start, s.unit.span.end) in gold_keys]
                    dist_list = [s for s in bundle["combined"] if (s.row["document_version_id"], s.unit.span.start, s.unit.span.end) not in gold_keys]
                    keep_set = set(id(s) for s in gold_list + dist_list[: max(0, 3 - len(gold_list))])
                    cands = [s for s in bundle["combined"] if id(s) in keep_set]
                slot_map = {}
                units = []
                for s_i, src in enumerate(cands, 1):
                    sid = f"E{s_i}"
                    s_obj = replace(src, id=sid)
                    slot_map[sid] = s_obj
                    units.append(s_obj.prompt())
                msgs = prod_messages(q["question"], len(gold_g2), units)
                t0 = time.perf_counter()
                err, raw, m = None, None, {}
                try:
                    raw, m = worker.score(msgs)
                except Exception as exc:
                    err = type(exc).__name__
                el = round((time.perf_counter() - t0) * 1000, 2)
                jv, ab, claims = False, False, []
                if err is None and raw is not None:
                    try:
                        st, claims = parse_prod_selection(raw, limit=3)
                        jv = True
                        ab = st == "abstain"
                    except ValueError:
                        jv = False
                sc = score_selection(claims, slot_map, gold_g2, json_valid=jv, abstained=ab, technical_error=err)
                row = {
                    "experiment": "M2_task_reformulation",
                    "variant": variant_name,
                    "scope": "screening",
                    "model": "Qwen/Qwen3-0.6B",
                    "id": q["id"],
                    "category": lab["category"],
                    "answerable": True,
                    "candidate_count": len(cands),
                    "raw_output": raw,
                    **sc,
                    "elapsed_ms": el,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()

            # Negative controls for M2-B_retrieved_top3 only (same for both since no gold exists)
            if variant_name == "M2-B_retrieved_top3":
                for idx in neg_idx:
                    bundle = ctx.frozen_o6_candidates(idx)
                    q, lab = bundle["question"], bundle["label"]
                    if (variant_name, q["id"]) in done_keys:
                        continue
                    cands = bundle["combined"][:3]
                    units = [replace(src, id=f"E{s_i}").prompt() for s_i, src in enumerate(cands, 1)]
                    msgs = prod_messages(q["question"], 1, units)
                    t0 = time.perf_counter()
                    err, raw, m = None, None, {}
                    try:
                        raw, m = worker.score(msgs)
                    except Exception as exc:
                        err = type(exc).__name__
                    el = round((time.perf_counter() - t0) * 1000, 2)
                    jv, ab, claims = False, False, []
                    if err is None and raw is not None:
                        try:
                            st, claims = parse_prod_selection(raw, limit=3)
                            jv = True
                            ab = st == "abstain"
                        except ValueError:
                            jv = False
                    sc = score_negative(claims, json_valid=jv, abstained=ab, technical_error=err)
                    row = {
                        "experiment": "M2_task_reformulation",
                        "variant": variant_name,
                        "scope": "screening",
                        "model": "Qwen/Qwen3-0.6B",
                        "id": q["id"],
                        "category": lab["category"],
                        "answerable": False,
                        "candidate_count": len(cands),
                        "raw_output": raw,
                        **sc,
                        "elapsed_ms": el,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
    print("[M2-AB DONE]", flush=True)


def run_m2_cd(ctx: FrozenDevelopmentContext, worker: ModelWorker) -> None:
    ans_idx, neg_idx = select_stratified_indices(ctx, ans_per_cat=3, neg_per_cat=2)
    out_path = OUT_DIR / "m2-task-formulation-results.jsonl"
    done_keys: set[tuple[str, str]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["variant"], r["id"]))

    with out_path.open("a", encoding="utf-8") as f:
        # --- M2-C: Pointwise candidate verification (SUPPORTED/NOT_SUPPORTED/UNCERTAIN) ---
        for idx in ans_idx:
            bundle = ctx.frozen_o3_o4_candidates(idx)
            q, lab, gold_g2 = bundle["question"], bundle["label"], bundle["gold_g2"]
            if ("M2-C", q["id"]) in done_keys:
                continue
            slot_map = {}
            verdicts = []
            supported_claims = []
            total_el = 0.0
            any_err = None
            all_jv = True
            for s_i, src in enumerate(bundle["combined"], 1):
                sid = f"E{s_i}"
                s_obj = replace(src, id=sid)
                slot_map[sid] = s_obj
                msgs = make_messages(M2C_POINTWISE_SYSTEM, {"question": q["question"], "source": s_obj.prompt()})
                t0 = time.perf_counter()
                err, raw, m = None, None, {}
                try:
                    raw, m = worker.score(msgs)
                except Exception as exc:
                    err = type(exc).__name__
                total_el += (time.perf_counter() - t0) * 1000
                if err is not None:
                    any_err = err
                    all_jv = False
                    verdicts.append({"id": sid, "error": err})
                    break
                try:
                    v = parse_m2c_json(raw)
                    verdicts.append({"id": sid, "verdict": v})
                    if v == "SUPPORTED":
                        supported_claims.append({"part": len(supported_claims) + 1, "id": sid})
                except ValueError:
                    all_jv = False
                    verdicts.append({"id": sid, "raw": raw, "invalid": True})
            sc = score_selection(
                supported_claims,
                slot_map,
                gold_g2,
                json_valid=all_jv,
                abstained=(all_jv and len(supported_claims) == 0),
                technical_error=any_err,
            )
            row = {
                "experiment": "M2_task_reformulation",
                "variant": "M2-C",
                "scope": "screening",
                "model": "Qwen/Qwen3-0.6B",
                "id": q["id"],
                "category": lab["category"],
                "answerable": True,
                "verdicts": verdicts,
                **sc,
                "elapsed_ms": round(total_el, 2),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        for idx in neg_idx:
            bundle = ctx.frozen_o6_candidates(idx)
            q, lab = bundle["question"], bundle["label"]
            if ("M2-C", q["id"]) in done_keys:
                continue
            verdicts = []
            supported_claims = []
            total_el = 0.0
            any_err = None
            all_jv = True
            for s_i, src in enumerate(bundle["combined"], 1):
                sid = f"E{s_i}"
                s_obj = replace(src, id=sid)
                msgs = make_messages(M2C_POINTWISE_SYSTEM, {"question": q["question"], "source": s_obj.prompt()})
                t0 = time.perf_counter()
                err, raw, m = None, None, {}
                try:
                    raw, m = worker.score(msgs)
                except Exception as exc:
                    err = type(exc).__name__
                total_el += (time.perf_counter() - t0) * 1000
                if err is not None:
                    any_err = err
                    all_jv = False
                    verdicts.append({"id": sid, "error": err})
                    break
                try:
                    v = parse_m2c_json(raw)
                    verdicts.append({"id": sid, "verdict": v})
                    if v == "SUPPORTED":
                        supported_claims.append({"part": len(supported_claims) + 1, "id": sid})
                except ValueError:
                    all_jv = False
                    verdicts.append({"id": sid, "raw": raw, "invalid": True})
            sc = score_negative(
                supported_claims,
                json_valid=all_jv,
                abstained=(all_jv and len(supported_claims) == 0),
                technical_error=any_err,
            )
            row = {
                "experiment": "M2_task_reformulation",
                "variant": "M2-C",
                "scope": "screening",
                "model": "Qwen/Qwen3-0.6B",
                "id": q["id"],
                "category": lab["category"],
                "answerable": False,
                "verdicts": verdicts,
                **sc,
                "elapsed_ms": round(total_el, 2),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        # --- M2-D: Explicit polarity classification on ALL 7 yes/no + 5 non-yes/no dev questions (oracle gold bundle) ---
        pol_indices = []
        non_yn = []
        for idx, q in enumerate(ctx.questions):
            lab = ctx.labels[q["id"]]
            if not lab["answerable"]:
                continue
            ep = expected_polarity_for_question(q["question"], lab)
            if ep in {"AFFIRMATIVE", "NEGATIVE"}:
                pol_indices.append(idx)
            elif len(non_yn) < 5:
                non_yn.append(idx)
        for idx in pol_indices + non_yn:
            bundle = ctx.frozen_o3_o4_candidates(idx)
            q, lab = bundle["question"], bundle["label"]
            if ("M2-D", q["id"]) in done_keys:
                continue
            gold_bundles = [ctx.make_bundle_payload(f"E{i}", s) for i, s in enumerate(bundle["gold_srcs"], 1)]
            exp_pol = expected_polarity_for_question(q["question"], lab)
            msgs = make_messages(M2D_POLARITY_SYSTEM, {"question": q["question"], "evidence": gold_bundles})
            t0 = time.perf_counter()
            err, raw, m = None, None, {}
            try:
                raw, m = worker.score(msgs)
            except Exception as exc:
                err = type(exc).__name__
            el = round((time.perf_counter() - t0) * 1000, 2)
            jv, pred = False, None
            if err is None and raw is not None:
                try:
                    pred = parse_m2d_json(raw)
                    jv = True
                except ValueError:
                    jv = False
            row = {
                "experiment": "M2_task_reformulation",
                "variant": "M2-D",
                "scope": "all_yesno_plus_5_controls",
                "model": "Qwen/Qwen3-0.6B",
                "id": q["id"],
                "category": lab["category"],
                "answerable": True,
                "expected_polarity": exp_pol,
                "predicted_polarity": pred,
                "polarity_correct": (jv and pred == exp_pol),
                "json_valid": jv,
                "technical_failure": err is not None,
                "raw_output": raw,
                "elapsed_ms": el,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print("[M2-CD DONE]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["m0", "m1", "m2-ab", "m2-cd"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    ctx = FrozenDevelopmentContext()
    with open_qwen06b_worker() as worker:
        if args.stage == "m0":
            run_m0(ctx, worker)
        elif args.stage == "m1":
            run_m1(ctx, worker, limit=args.limit)
        elif args.stage == "m2-ab":
            run_m2_ab(ctx, worker)
        elif args.stage == "m2-cd":
            run_m2_cd(ctx, worker)


if __name__ == "__main__":
    main()
