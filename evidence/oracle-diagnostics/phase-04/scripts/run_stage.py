#!/usr/bin/env python3
"""Resumable stage runner for PHASE 04 Oracle-Context Diagnostics (O3, O4, O6 + O5/Summary).

Reuses the exact same deterministic seed, corpus, BERT+FAISS index, and seccomp Qwen3-0.6B worker
without re-running already completed O1 (60/60) and O2 (40/40) checkpoints.
"""

import argparse
import json
import math
import random
import re
import resource
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

REPO = Path(".")
OUT = Path("evidence/oracle-diagnostics/phase-04")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(OUT))

from build_part_10_dataset import AS_OF, load, parsed, sha256
from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.embedding_providers import LocalSafetensorProvider, ModelSpec
from rag_chatbot.evidence_assessment import _lower, _units
from rag_chatbot.grounded.claims import Claim, Source, citation, parse
from rag_chatbot.grounded.pipeline import _matches_part
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.index_lifecycle import EXCLUDED_STATUSES, Index
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.model_worker import ModelWorker
from rag_chatbot.query_processing import analyze
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile
from rag_chatbot.semantic_evidence import _header_spans, requirements

from run_oracle_diagnostics import (
    SEED,
    DiagnosticQwenModel,
    expected_polarity_for_question,
    parse_bundle_json,
    percentile,
    wilson_ci,
)


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("o3", "o4", "o6_summary"), required=True)
    args = ap.parse_args()

    t_start = time.perf_counter()
    dataset_root = REPO / "data/evaluation/part-10"
    mroot = REPO / ".rag-models"

    bert_desc, bert_chk = read_json(mroot, Path("part-06.7-bert.json"), 131072)
    bert_snap = mroot / f"{bert_chk}-snapshot"
    qwen_desc, qwen_chk = read_json(mroot, Path("part-07-qwen3-instruct.json"), 131072)
    qwen_snap = mroot / f"{qwen_chk}-snapshot"

    registry = [r for r in load(dataset_root / "registry.json") if r["split"] == "development"]
    questions = load(dataset_root / "development-questions.json")
    labels_list = load(dataset_root / "development-labels.json")
    labels = {item["id"]: item for item in labels_list}

    sources = [(row, parsed(dataset_root, row)) for row in registry if row["status"] not in EXCLUDED_STATUSES]
    chunk_manifest = build_chunks(sources, Strategy("article", 500, 50))
    manifest_sha = sha256((dataset_root / "manifest.json").read_bytes())

    t_bert = time.perf_counter()
    bert_spec = ModelSpec(**bert_desc["spec"])
    bert_provider = LocalSafetensorProvider(bert_snap, bert_spec, bert_desc["files"], enabled=True)
    bert_load_ms = (time.perf_counter() - t_bert) * 1000

    t_idx = time.perf_counter()
    idx_config = load(REPO / "configs/indexing.yaml") | {
        "dimension": bert_provider.spec.dimension, "dense_k": 20, "sparse_k": 20,
    }
    index = Index(chunk_manifest, manifest_sha, bert_provider, idx_config, backend="faiss")
    index_build_ms = (time.perf_counter() - t_idx) * 1000
    engine = RetrievalEngine(index)
    d_shallow = RetrievalProfile(
        mode="hybrid", query_profile="normalized", expansion=True,
        dense_k=8, sparse_k=8, weights=(0.3, 0.7), rrf_constant=60,
        rerank_mode="DISABLED", rerank_k=12, final_k=6, context_chars=3000,
        evidence_policy="span-v3",
    )

    ret_cache = {q["id"]: engine.retrieve(q["question"], d_shallow, filters={"effective_on": AS_OF}) for q in questions}

    all_sources_list = []
    sources_by_chunk = defaultdict(list)
    sources_by_doc_article = defaultdict(list)
    sources_by_version = defaultdict(list)
    for row in index.rows:
        for u in _units(row):
            scope = (*u.scope, *_header_spans(row, u))
            src = Source("", row, u, scope, False)
            all_sources_list.append(src)
            sources_by_chunk[row["chunk_id"]].append(src)
            sources_by_doc_article[(row["document_version_id"], u.article)].append(src)
            sources_by_version[row["document_version_id"]].append(src)

    def find_gold_sources(label):
        gold_g2 = [e for e in label["evidence"] if e.get("grade") == 2]
        matched = []
        for ge in gold_g2:
            g_ver = ge["version_id"]
            g_start, g_end = ge["span"]
            cands = sources_by_version.get(g_ver, [])
            exact = [s for s in cands if s.unit.span.start == g_start and s.unit.span.end == g_end]
            if not exact:
                exact = [s for s in cands if max(s.unit.span.start, g_start) < min(s.unit.span.end, g_end)]
                exact.sort(key=lambda s: -(min(s.unit.span.end, g_end) - max(s.unit.span.start, g_start)))
            if exact:
                matched.append((ge, exact[0]))
        return gold_g2, matched

    def make_bundle_payload(slot_id, src):
        row, u = src.row, src.unit
        siblings = [
            other.unit.span.text
            for other in sources_by_doc_article.get((row["document_version_id"], u.article), ())
            if other.unit.span != u.span and other.unit.paragraph == u.paragraph
            and other.unit.span not in src.scope
        ]
        xrefs = []
        ref_m = re.search(r"\b(\d+)\s*(?:inci|ıncı|uncu|üncü|nci|ncı|\.)\s+madde", _lower(u.span.text))
        if ref_m:
            target_art = ref_m.group(1)
            for other in all_sources_list:
                if other.unit.article == target_art and other.row["document_status"] == "ACTIVE":
                    stem = Path(row["source_path"]).stem.split("-")[0]
                    ostem = Path(other.row["source_path"]).stem.split("-")[0]
                    if stem == ostem and other.row["document_version_id"] != row["document_version_id"]:
                        xrefs.append(f"[{other.row['title']} Madde {target_art}] {other.unit.span.text}")
                        break
        payload = {
            "id": slot_id, "title": row["title"], "effective_status": row["document_status"],
            "article": u.article, "scope": [p.text for p in src.scope], "text": u.span.text,
        }
        if siblings:
            payload["related_article_context"] = siblings[:2]
        if xrefs:
            payload["cross_referenced_provision"] = xrefs[:1]
        return payload

    def select_hard_distractors(gold_keys, ret_result, target=5):
        picked = []
        seen = set(gold_keys)
        for item in ret_result["pool"]:
            for src in sources_by_chunk.get(item["chunk_id"], ()):
                k = (src.row["document_version_id"], src.unit.span.start, src.unit.span.end)
                if k in seen or len(src.unit.span.text.strip()) < 25:
                    continue
                seen.add(k)
                picked.append(src)
                if len(picked) >= target:
                    return picked
        for src in all_sources_list:
            if src.row["document_status"] != "ACTIVE":
                continue
            k = (src.row["document_version_id"], src.unit.span.start, src.unit.span.end)
            if k in seen or len(src.unit.span.text.strip()) < 25:
                continue
            seen.add(k)
            picked.append(src)
            if len(picked) >= target:
                return picked
        return picked

    def check_selection_exact(claims_list, slot_map, gold_g2):
        if len(claims_list) != len(gold_g2):
            return False
        chosen_keys = set()
        for cl in claims_list:
            cid = cl.citation if isinstance(cl, Claim) else cl["id"]
            src = slot_map.get(cid)
            if src is None:
                return False
            chosen_keys.add((src.row["document_version_id"], src.unit.span.start, src.unit.span.end))
        for ge in gold_g2:
            g_ver, (g_start, g_end) = ge["version_id"], ge["span"]
            if not any(v == g_ver and s == g_start and e == g_end for v, s, e in chosen_keys):
                return False
        return True

    def run_existing_verifier(q_text, claims_list, slot_map):
        q_obj = analyze(q_text)
        wanted = requirements(q_obj)
        if not wanted or len(wanted) != len(claims_list):
            return False, "REQUIREMENT_COUNT_MISMATCH", "semantic_support"
        for cl, item in zip(claims_list, wanted):
            c_obj = cl if isinstance(cl, Claim) else Claim(cl["part"], cl["id"])
            try:
                citation(c_obj, slot_map, AS_OF, allow_undated=False,
                         article=item.request.article, clause=item.request.clause)
            except ValueError as err:
                return False, f"CITATION_INTEGRITY:{err}", "citation_integrity"
        ok = all(_matches_part(item, slot_map[cl.citation if isinstance(cl, Claim) else cl["id"]], None) is not None
                 for cl, item in zip(claims_list, wanted))
        if not ok:
            return False, "CLAIM_SUPPORT_INCOMPLETE", "semantic_support"
        return True, None, None

    settings = Settings(timeout_seconds=60, load_seconds=90)
    t_qwen = time.perf_counter()
    with ModelWorker(DiagnosticQwenModel, qwen_snap, qwen_desc, settings, load_timeout=90, network_denied=True) as worker:
        qwen_load_ms = (time.perf_counter() - t_qwen) * 1000
        worker_runtime = dict(worker.runtime)
        print(f"[STAGE={args.stage}] Worker ready in {qwen_load_ms:.0f}ms | seccomp={worker.network_denied}", flush=True)

        if args.stage == "o3":
            o3_path = OUT / "oracle-hard-distractors.jsonl"
            done = {r["id"] for r in load_jsonl(o3_path)}
            with o3_path.open("a", encoding="utf-8") as f_o3:
                for idx, q in enumerate(questions):
                    qid, qtext = q["id"], q["question"]
                    lab = labels[qid]
                    if not lab["answerable"] or qid in done:
                        continue
                    gold_g2, matched = find_gold_sources(lab)
                    gold_srcs = [src for _, src in matched]
                    gold_keys = {(s.row["document_version_id"], s.unit.span.start, s.unit.span.end) for s in gold_srcs}
                    distractors = select_hard_distractors(gold_keys, ret_cache[qid], target=5)
                    combined = list(gold_srcs) + list(distractors)
                    random.Random(SEED + 1000 + idx).shuffle(combined)
                    slot_map, o3_units, gold_slots = {}, [], []
                    for s_i, src in enumerate(combined, 1):
                        sid = f"E{s_i}"
                        s_obj = replace(src, id=sid)
                        slot_map[sid] = s_obj
                        o3_units.append(s_obj.prompt())
                        if (src.row["document_version_id"], src.unit.span.start, src.unit.span.end) in gold_keys:
                            gold_slots.append(sid)
                    t0 = time.perf_counter()
                    err3, raw3, m3 = None, None, {}
                    try:
                        raw3, m3 = worker.score(qtext, len(gold_g2), o3_units)
                    except Exception as exc:
                        err3 = type(exc).__name__
                    el3 = (time.perf_counter() - t0) * 1000
                    jv3, cl3, ab3 = False, (), False
                    if err3 is None and raw3 is not None:
                        try:
                            cl3 = parse(raw3, 3)
                            jv3 = True
                            ab3 = len(cl3) == 0
                        except ValueError:
                            jv3 = False
                    rc3 = jv3 and not ab3 and check_selection_exact(cl3, slot_map, gold_g2)
                    ws3 = jv3 and not ab3 and not rc3
                    v3_ok, v3_rsn, v3_stg = (run_existing_verifier(qtext, cl3, slot_map) if (jv3 and not ab3) else (False, "NO_CLAIMS", None))
                    row3 = {
                        "id": qid, "category": lab["category"], "required_parts": len(gold_g2),
                        "complete_gold_available": len(matched) == len(gold_g2), "unit_count": len(o3_units),
                        "distractor_count": len(distractors), "gold_slots": gold_slots,
                        "raw_output": raw3, "json_valid": jv3, "abstained": ab3,
                        "raw_correct_selection": rc3, "wrong_selection": ws3,
                        "missing_parts": jv3 and not ab3 and len(cl3) < len(gold_g2),
                        "verifier_accepted": v3_ok, "verifier_reason": v3_rsn, "verifier_stage": v3_stg,
                        "error": err3, "elapsed_ms": round(el3, 2),
                        "input_tokens": m3.get("input_tokens"), "output_tokens": m3.get("output_tokens"),
                        "peak_rss_mib": m3.get("peak_rss_mib"),
                    }
                    f_o3.write(json.dumps(row3, ensure_ascii=False) + "\n")
                    f_o3.flush()
            all_o3 = load_jsonl(o3_path)
            print(f"[O3 COMPLETE] n={len(all_o3)} raw_correct={sum(r['raw_correct_selection'] for r in all_o3)}/40 wrong={sum(r['wrong_selection'] for r in all_o3)} abstain={sum(r['abstained'] for r in all_o3)}", flush=True)
            return

        if args.stage == "o4":
            o4_path = OUT / "oracle-scope-bundles.jsonl"
            done = {r["id"] for r in load_jsonl(o4_path)}
            with o4_path.open("a", encoding="utf-8") as f_o4:
                for idx, q in enumerate(questions):
                    qid, qtext = q["id"], q["question"]
                    lab = labels[qid]
                    if not lab["answerable"] or qid in done:
                        continue
                    gold_g2, matched = find_gold_sources(lab)
                    gold_srcs = [src for _, src in matched]
                    gold_keys = {(s.row["document_version_id"], s.unit.span.start, s.unit.span.end) for s in gold_srcs}
                    distractors = select_hard_distractors(gold_keys, ret_cache[qid], target=5)
                    combined = list(gold_srcs) + list(distractors)
                    random.Random(SEED + 1000 + idx).shuffle(combined)
                    slot_map, o4_bundles, gold_slots = {}, [], []
                    for s_i, src in enumerate(combined, 1):
                        sid = f"E{s_i}"
                        s_obj = replace(src, id=sid)
                        slot_map[sid] = s_obj
                        o4_bundles.append(make_bundle_payload(sid, s_obj))
                        if (src.row["document_version_id"], src.unit.span.start, src.unit.span.end) in gold_keys:
                            gold_slots.append(sid)
                    t0 = time.perf_counter()
                    err4, raw4, m4 = None, None, {}
                    try:
                        raw4, m4 = worker.score(qtext, len(gold_g2), o4_bundles, "bundle")
                    except Exception as exc:
                        err4 = type(exc).__name__
                    el4 = (time.perf_counter() - t0) * 1000
                    jv4, st4, cl4, ab4 = False, None, [], False
                    if err4 is None and raw4 is not None:
                        try:
                            st4, cl4 = parse_bundle_json(raw4, 3)
                            jv4 = True
                            ab4 = (st4 == "abstain")
                        except ValueError:
                            jv4 = False
                    rc4 = jv4 and not ab4 and check_selection_exact(cl4, slot_map, gold_g2)
                    ws4 = jv4 and not ab4 and not rc4
                    exp_pol = expected_polarity_for_question(qtext, lab)
                    is_yesno = (exp_pol in {"affirmative", "negative"})
                    pred_pol = cl4[0]["polarity"] if (cl4 and len(cl4) == 1) else None
                    pol_correct = (pred_pol == exp_pol) if (is_yesno and rc4) else None
                    v4_ok, v4_rsn, v4_stg = (run_existing_verifier(qtext, cl4, slot_map) if (jv4 and not ab4) else (False, "NO_CLAIMS", None))
                    row4 = {
                        "id": qid, "category": lab["category"], "required_parts": len(gold_g2),
                        "complete_gold_available": len(matched) == len(gold_g2), "unit_count": len(o4_bundles),
                        "distractor_count": len(distractors), "gold_slots": gold_slots,
                        "is_yes_no": is_yesno, "expected_polarity": exp_pol, "predicted_polarity": pred_pol,
                        "polarity_correct": pol_correct,
                        "raw_output": raw4, "json_valid": jv4, "abstained": ab4,
                        "raw_correct_selection": rc4, "wrong_selection": ws4,
                        "missing_parts": jv4 and not ab4 and len(cl4) < len(gold_g2),
                        "verifier_accepted": v4_ok, "verifier_reason": v4_rsn, "verifier_stage": v4_stg,
                        "error": err4, "elapsed_ms": round(el4, 2),
                        "input_tokens": m4.get("input_tokens"), "output_tokens": m4.get("output_tokens"),
                        "peak_rss_mib": m4.get("peak_rss_mib"),
                    }
                    f_o4.write(json.dumps(row4, ensure_ascii=False) + "\n")
                    f_o4.flush()
            all_o4 = load_jsonl(o4_path)
            print(f"[O4 COMPLETE] n={len(all_o4)} raw_correct={sum(r['raw_correct_selection'] for r in all_o4)}/40 wrong={sum(r['wrong_selection'] for r in all_o4)} abstain={sum(r['abstained'] for r in all_o4)}", flush=True)
            return

        if args.stage == "o6_summary":
            o6_rows = []
            for idx, q in enumerate(questions):
                qid, qtext = q["id"], q["question"]
                lab = labels[qid]
                if lab["answerable"]:
                    continue
                cands = select_hard_distractors(set(), ret_cache[qid], target=5)
                random.Random(SEED + 2000 + idx).shuffle(cands)
                slot_map, o6_units = {}, []
                for s_i, src in enumerate(cands, 1):
                    sid = f"E{s_i}"
                    s_obj = replace(src, id=sid)
                    slot_map[sid] = s_obj
                    o6_units.append(s_obj.prompt())
                t0 = time.perf_counter()
                err6, raw6, m6 = None, None, {}
                try:
                    raw6, m6 = worker.score(qtext, 1, o6_units)
                except Exception as exc:
                    err6 = type(exc).__name__
                el6 = (time.perf_counter() - t0) * 1000
                jv6, cl6, ab6 = False, (), False
                if err6 is None and raw6 is not None:
                    try:
                        cl6 = parse(raw6, 3)
                        jv6 = True
                        ab6 = len(cl6) == 0
                    except ValueError:
                        jv6 = False
                wrong_sel = jv6 and not ab6
                v6_ok, v6_rsn, v6_stg = (run_existing_verifier(qtext, cl6, slot_map) if wrong_sel else (False, "ABSTAINED_OR_INVALID", None))
                o6_rows.append({
                    "id": qid, "category": lab["category"], "expected_status": lab["expected_status"],
                    "unit_count": len(o6_units), "raw_output": raw6, "json_valid": jv6,
                    "correct_abstention": (jv6 and ab6 and err6 is None),
                    "wrong_selection": wrong_sel,
                    "verifier_accepted_wrong": (wrong_sel and v6_ok),
                    "verifier_rejected_wrong": (wrong_sel and not v6_ok),
                    "verifier_reason": v6_rsn, "error": err6, "elapsed_ms": round(el6, 2),
                    "input_tokens": m6.get("input_tokens"), "output_tokens": m6.get("output_tokens"),
                    "peak_rss_mib": m6.get("peak_rss_mib"),
                })

            (OUT / "negative-control-results.json").write_text(json.dumps({
                "total_negative": len(o6_rows),
                "correct_raw_abstentions": sum(r["correct_abstention"] for r in o6_rows),
                "wrong_raw_selections": sum(r["wrong_selection"] for r in o6_rows),
                "verifier_accepted_wrong": sum(r["verifier_accepted_wrong"] for r in o6_rows),
                "verifier_rejected_wrong": sum(r["verifier_rejected_wrong"] for r in o6_rows),
                "json_invalid": sum(not r["json_valid"] and r["error"] is None for r in o6_rows),
                "technical_failures": sum(r["error"] is not None for r in o6_rows),
                "by_category": {
                    cat: {
                        "total": sum(1 for r in o6_rows if r["category"] == cat),
                        "correct_raw_abstention": sum(1 for r in o6_rows if r["category"] == cat and r["correct_abstention"]),
                        "wrong_raw_selection": sum(1 for r in o6_rows if r["category"] == cat and r["wrong_selection"]),
                        "verifier_accepted_wrong": sum(1 for r in o6_rows if r["category"] == cat and r["verifier_accepted_wrong"]),
                    }
                    for cat in sorted({r["category"] for r in o6_rows})
                },
                "rows": o6_rows,
            }, indent=2, ensure_ascii=False))

            # Aggregate O1..O6
            o1_rows = load_jsonl(OUT / "o1-current-baseline.jsonl")
            o2_rows = load_jsonl(OUT / "oracle-gold-only.jsonl")
            o3_rows = load_jsonl(OUT / "oracle-hard-distractors.jsonl")
            o4_rows = load_jsonl(OUT / "oracle-scope-bundles.jsonl")

            def audit_verifier(name, rows):
                corr = [r for r in rows if r["raw_correct_selection"]]
                wrong = [r for r in rows if r["wrong_selection"]]
                return {
                    "condition": name,
                    "correct_proposals": len(corr),
                    "correct_accepted": sum(r["verifier_accepted"] for r in corr),
                    "correct_rejected_false_rejection": sum(not r["verifier_accepted"] for r in corr),
                    "false_rejection_rate": round(sum(not r["verifier_accepted"] for r in corr) / len(corr), 4) if corr else None,
                    "false_rejection_by_stage": dict(Counter(r["verifier_stage"] for r in corr if not r["verifier_accepted"])),
                    "false_rejection_by_reason": dict(Counter(r["verifier_reason"] for r in corr if not r["verifier_accepted"])),
                    "incorrect_proposals": len(wrong),
                    "incorrect_rejected": sum(not r["verifier_accepted"] for r in wrong),
                    "incorrect_accepted": sum(r["verifier_accepted"] for r in wrong),
                }

            o5_summary = {
                "O2_gold_only": audit_verifier("O2_gold_only", o2_rows),
                "O3_gold_plus_hard_distractors": audit_verifier("O3_gold_plus_hard_distractors", o3_rows),
                "O4_scope_preserving_bundles": audit_verifier("O4_scope_preserving_bundles", o4_rows),
                "O6_negative_controls": {
                    "incorrect_proposals": sum(r["wrong_selection"] for r in o6_rows),
                    "incorrect_rejected": sum(r["verifier_rejected_wrong"] for r in o6_rows),
                    "incorrect_accepted": sum(r["verifier_accepted_wrong"] for r in o6_rows),
                },
            }
            (OUT / "verifier-false-rejections.json").write_text(json.dumps(o5_summary, indent=2, ensure_ascii=False))

            def summarize_cond(name, rows, is_neg=False):
                lat = [r["elapsed_ms"] for r in rows if r.get("elapsed_ms") is not None]
                toks = [r["input_tokens"] for r in rows if r.get("input_tokens") is not None]
                rss_vals = [r["peak_rss_mib"] for r in rows if r.get("peak_rss_mib") is not None]
                n = len(rows)
                if is_neg:
                    k_abs = sum(r["correct_abstention"] for r in rows)
                    return {
                        "condition": name, "n": n,
                        "correct_abstention": k_abs, "correct_abstention_rate": round(k_abs / n, 4),
                        "correct_abstention_wilson_95": wilson_ci(k_abs, n),
                        "wrong_selection": sum(r["wrong_selection"] for r in rows),
                        "verifier_accepted_wrong": sum(r["verifier_accepted_wrong"] for r in rows),
                        "technical_failures": sum(r["error"] is not None for r in rows),
                        "latency_p50_ms": percentile(lat, 50), "latency_p95_ms": percentile(lat, 95),
                        "input_tokens_max": max(toks) if toks else None,
                        "peak_rss_mib": round(max(rss_vals), 2) if rss_vals else None,
                    }
                k_raw = sum(r["raw_correct_selection"] for r in rows)
                k_ver = sum(r["verifier_accepted"] and r["raw_correct_selection"] for r in rows)
                by_cat = {}
                for cat in sorted({r["category"] for r in rows}):
                    cr = [r for r in rows if r["category"] == cat]
                    kc = sum(r["raw_correct_selection"] for r in cr)
                    by_cat[cat] = {
                        "n": len(cr), "raw_correct": kc, "raw_rate": round(kc / len(cr), 4),
                        "wilson_95": wilson_ci(kc, len(cr)),
                        "wrong_selection": sum(r["wrong_selection"] for r in cr),
                        "abstained": sum(r["abstained"] for r in cr),
                        "verifier_accepted_correct": sum(r["verifier_accepted"] and r["raw_correct_selection"] for r in cr),
                    }
                pol_rows = [r for r in rows if r.get("is_yes_no")]
                pol_info = None
                if pol_rows:
                    pk = sum(1 for r in pol_rows if r.get("polarity_correct") is True)
                    pol_info = {"yes_no_total": len(pol_rows), "raw_sel_correct": sum(r["raw_correct_selection"] for r in pol_rows),
                                "polarity_correct": pk, "polarity_rate": round(pk / len(pol_rows), 4),
                                "wilson_95": wilson_ci(pk, len(pol_rows))}
                return {
                    "condition": name, "n": n,
                    "complete_gold_available": sum(r["complete_gold_available"] for r in rows),
                    "json_valid": sum(r["json_valid"] for r in rows),
                    "raw_correct_selection": k_raw, "raw_correct_rate": round(k_raw / n, 4),
                    "raw_correct_wilson_95": wilson_ci(k_raw, n),
                    "wrong_selection": sum(r["wrong_selection"] for r in rows),
                    "abstained": sum(r["abstained"] for r in rows),
                    "missing_parts": sum(r["missing_parts"] for r in rows),
                    "verifier_accepted_correct": k_ver, "verifier_accepted_rate": round(k_ver / n, 4),
                    "verifier_accepted_wilson_95": wilson_ci(k_ver, n),
                    "technical_failures": sum(r["error"] is not None for r in rows),
                    "exceeded_35s_prod_timeout": sum((r["elapsed_ms"] or 0) > 35000 for r in rows),
                    "exceeded_8s_prod_p95_budget": sum((r["elapsed_ms"] or 0) > 8000 for r in rows),
                    "latency_p50_ms": percentile(lat, 50), "latency_p95_ms": percentile(lat, 95),
                    "input_tokens_p50": percentile(toks, 50), "input_tokens_max": max(toks) if toks else None,
                    "peak_rss_mib": round(max(rss_vals), 2) if rss_vals else None,
                    "polarity": pol_info,
                    "by_category": by_cat,
                }

            o1_ans = [r for r in o1_rows if r["answerable"]]
            o1_neg = [r for r in o1_rows if not r["answerable"]]
            o1_lat = [r["elapsed_ms"] for r in o1_rows]
            o1_summary = {
                "condition": "O1_current_d_shallow", "n_total": 60, "n_answerable": 40, "n_negative": 20,
                "ret_complete_top10": sum(r["ret_complete_top10"] for r in o1_ans),
                "published_correct": sum(r["published_correct"] for r in o1_ans),
                "published_correct_wilson_95": wilson_ci(sum(r["published_correct"] for r in o1_ans), 40),
                "negative_abstentions": sum(r["status"] != "ANSWERED" and r["status"] != "CONTEXT_BUDGET" for r in o1_neg),
                "inference_requested_answerable": sum(r["inference_requested"] for r in o1_ans),
                "latency_p50_ms": percentile(o1_lat, 50), "latency_p95_ms": percentile(o1_lat, 95),
                "peak_rss_mib": round(max((r["peak_rss_mib"] for r in o1_rows if r.get("peak_rss_mib")), default=0.0), 2),
            }

            stats = {
                "O1": o1_summary,
                "O2": summarize_cond("O2_gold_only", o2_rows),
                "O3": summarize_cond("O3_gold_plus_hard_distractors", o3_rows),
                "O4": summarize_cond("O4_scope_preserving_bundles", o4_rows),
                "O6": summarize_cond("O6_negative_controls", o6_rows, is_neg=True),
            }
            (OUT / "statistical-summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

            res_meas = {
                "o6_stage_wall_seconds": round(time.perf_counter() - t_start, 2),
                "parent_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
                "bert_load_ms": round(bert_load_ms, 2),
                "index_build_ms": round(index_build_ms, 2),
                "qwen_load_ms": round(qwen_load_ms, 2),
                "qwen_worker_runtime": worker_runtime,
                "worker_network_denied": True,
                "per_condition_latency_rss": {k: {"p50_ms": v["latency_p50_ms"], "p95_ms": v["latency_p95_ms"], "peak_rss_mib": v["peak_rss_mib"]} for k, v in stats.items()},
            }
            (OUT / "resource-measurements.json").write_text(json.dumps(res_meas, indent=2, ensure_ascii=False))

            best_realistic = max(stats["O3"]["raw_correct_rate"], stats["O4"]["raw_correct_rate"])
            if best_realistic >= 0.90:
                band = ">=90%: STRONG_RETAIN_QWEN3_0_6B"
            elif best_realistic >= 0.80:
                band = "80-89%: RETAIN_QWEN3_0_6B_CONDITIONAL"
            elif best_realistic >= 0.60:
                band = "60-79%: INVESTIGATE_TASK_AND_CONTEXT_BEFORE_DECIDING"
            else:
                band = "<60%: CONSIDER_STRONGER_LOCAL_MODEL"

            decision = {
                "o2_raw_correct_rate": stats["O2"]["raw_correct_rate"],
                "o3_raw_correct_rate": stats["O3"]["raw_correct_rate"],
                "o4_raw_correct_rate": stats["O4"]["raw_correct_rate"],
                "o6_raw_abstention_rate": stats["O6"]["correct_abstention_rate"],
                "decision_band": band,
                "verifier_false_rejection_o2": o5_summary["O2_gold_only"]["false_rejection_rate"],
                "verifier_false_rejection_o3": o5_summary["O3_gold_plus_hard_distractors"]["false_rejection_rate"],
                "verifier_false_rejection_o4": o5_summary["O4_scope_preserving_bundles"]["false_rejection_rate"],
            }
            (OUT / "architecture-decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False))
            print("=== ALL O1-O6 DIAGNOSTICS & SUMMARIES COMPLETE ===", flush=True)
            print(json.dumps(decision, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
