#!/usr/bin/env python3
"""Corrected independent evaluator for PART 10.1d (offline replay, exposed diagnostic, and fresh locked validation).

METHODOLOGICAL CORRECTIONS OVER PART 10.1c EVALUATOR (Section 8):
1. Logical answer-block & proposition-aware claim extraction:
   - Splits rendered answers by explicit citation-anchored logical blocks rather than raw physical newlines.
   - Distinguishes structural metadata (document title, table headers, row labels) from substantive factual
     propositions, qualifiers/exceptions, and yes/no polarity assertions.
   - Never infers factual support solely from a [Sid] marker on a physical line.
2. Typed relational & proposition-correspondence claim verification:
   - Never accepts loose lexical/stem overlap (>= 0.85) as sufficient positive factual support.
   - Verifies exact correspondence against verified active canonical projection text (normalizing soft-wrap
     whitespace), signed numbers + units (working vs calendar days, hours, currency, %, temperatures),
     negation/modality consistency, and predicate/argument alignment; classifies ambiguous cases as UNCERTAIN.
3. Proposition-block realization:
   - Requires required_facts AND core proposition terms (actor/action/object/condition/value) to co-occur
     within the SAME cited logical block (not scattered across unrelated sentences).
4. Four-level retrieval & span coverage:
   - Separately reports partial span overlap, complete single-span containment, union-of-spans complete
     coverage, and complete required evidence-set coverage.
5. Direct actual-execution telemetry:
   - Reads direct per-call model-visible candidates and actual packed slots from execution records
     when present (reporting telemetry_source explicitly for historical replay vs revised execution).
6. Full 100-question blinded human-review package generation (explicitly BLOCKED_NOT_PERFORMED).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rag_chatbot.factual_verification import is_adversarial_prompt_injection

from diagnostics.common import SEED, mcnemar_exact, paired_bootstrap_ci, percentile, wilson_ci  # noqa: E402
from rag_chatbot.advanced_chunks import project  # noqa: E402
from rag_chatbot.document_input import Limits  # noqa: E402
from rag_chatbot.document_parsers import parse_bytes  # noqa: E402

SAFE_ABSTENTION_STATUSES = {
    "INSUFFICIENT_EVIDENCE",
    "INELIGIBLE_SOURCE",
    "CONFLICTING_EVIDENCE",
    "UNCERTAIN_EFFECTIVE_STATUS",
    "AMBIGUOUS_QUESTION",
    "CONTEXT_BUDGET",
}
TECHNICAL_FAILURE_STATUSES = {
    "TIMEOUT",
    "INTERNAL_ERROR",
    "MODEL_UNAVAILABLE",
    "INVALID_MODEL_OUTPUT",
    "DISABLED",
}

MANDATORY_TARGETS = {
    "macro_recall_at_10_min": 0.90,
    "complete_effective_delivery_min_hits": 54,
    "complete_effective_delivery_denom": 60,
    "strict_complete_answers_min_hits": 48,
    "strict_complete_answers_denom": 60,
    "multi_evidence_min_hits": 11,
    "multi_evidence_denom": 15,
    "deliberate_negative_abstention_min_hits": 36,
    "deliberate_negative_abstention_denom": 40,
    "abstention_precision_min": 0.80,
    "individual_citation_support_min": 0.95,
    "unsupported_factual_claim_rate_max": 0.05,
    "accepted_fabricated_citations_max": 0,
    "source_eligibility_bypasses_max": 0,
    "warm_p95_seconds_max": 8.0,
}

_TR_LOWER = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")
_WORD_RE = re.compile(r"[0-9a-zçğıöşü]+")
_SIGNED_NUM_UNIT_RE = re.compile(
    r"(?:(?<!\d)([+-])?\s*(\d+(?:[.,]\d+)?))\s*"
    r"(?:(iş|mesai|çalışma|takvim)\s+)?"
    r"(gün|hafta|ay|yıl|saat|dakika|tl|lira|puan|kredi|%|°c|derece|kişi|üye|ders|adet|seans)?"
)
_CIT_TAG_RE = re.compile(r"\[(S[1-9][0-9]?|E[1-9][0-9]?)\]")
_NEG_CUE_RE = re.compile(
    r"\b(?:hayır|değildir|değil|yasak\w*|yapılmaz|verilmez|edilmez|açılmaz|eklenmez|sayılmaz|"
    r"beklenmez|olmaz|uzatılmaz|kabul\s+edilmez|uygulanmaz|izin\s+verilmez|mümkün\s+değildir|"
    r"devredilemez|paylaşılamaz|geçemez|aşamaz|[a-zçğıöşü]{3,}(?:amaz|emez|ılmaz|ilmez))\b"
)
_STOPWORDS = frozenset(
    "ve veya ile için bu şu o bir da de ta te ki mi mı mu mü olarak göre uyarınca "
    "kadar ilgili kapsamında olan olup her tüm bütün en gibi ise ancak fakat".split()
)
_CAVEAT_PREFIX = "bu yanıt kurgusal test kaynaklarına dayanır"
_METADATA_LINE_RE = re.compile(
    r"^(?:kurgusal\s+test\s+belgesi\b|madde\s+\d+|uygulama\s+başlığı\b|kayıt\s+ögesi\b|çizelge\s+satırı\s+\d+)",
    re.I,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tr_lower(text: str) -> str:
    return (text or "").translate(_TR_LOWER).lower()


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", _tr_lower(text)).strip()


def _content_tokens(text: str) -> set[str]:
    out = set()
    for tok in _WORD_RE.findall(_tr_lower(text)):
        if tok in _STOPWORDS:
            continue
        if tok.isdigit() or len(tok) >= 3:
            out.add(tok)
    return out


def _stem_match(token: str, pool: set[str]) -> bool:
    if token in pool:
        return True
    if token.isdigit():
        return token in pool
    root = token[: max(4, min(len(token), 6))]
    return any(p.startswith(root) or token.startswith(p[: max(4, min(len(p), 6))]) for p in pool if not p.isdigit())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_corpus_projections(dataset_root: Path, registry: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_version: dict[str, dict[str, Any]] = {}
    for rec in registry:
        raw = (dataset_root / rec["source_path"]).read_bytes()
        parsed = parse_bytes(rec["document_id"], rec["document_type"], raw, Limits())
        if parsed.status != "SUCCESS":
            raise RuntimeError(f"Failed parsing {rec['source_path']}: {parsed.status}")
        proj_text, _ = project(parsed.blocks)
        by_version[rec["version_id"]] = {"record": rec, "projection": proj_text}
    return by_version


def _overlap_len(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _union_coverage_ratio(gold_start: int, gold_end: int, intervals: list[tuple[int, int]]) -> float:
    gold_len = max(1, gold_end - gold_start)
    clipped = sorted((max(gold_start, s), min(gold_end, e)) for s, e in intervals if _overlap_len(gold_start, gold_end, s, e) > 0)
    if not clipped:
        return 0.0
    merged: list[list[int]] = []
    for s, e in clipped:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    covered = sum(e - s for s, e in merged)
    return covered / gold_len


def _gold_span_status(gold: dict[str, Any], cand_spans: list[tuple[str, int, int]]) -> dict[str, bool]:
    gv = gold["version_id"]
    gs, ge = int(gold["span"][0]), int(gold["span"][1])
    same_ver = [(s, e) for v, s, e in cand_spans if v == gv]
    partial = any(_overlap_len(gs, ge, s, e) > 0 for s, e in same_ver)
    # Complete single-span containment (allowing up to 4-char leading paragraph marker like '(1) ' omitted by _MARKER)
    complete_single = any(s <= gs + 4 and ge <= e for s, e in same_ver)
    union_cov = _union_coverage_ratio(gs, ge, same_ver) >= 0.92
    return {
        "partial_overlap": partial,
        "complete_containment": complete_single,
        "union_complete_coverage": union_cov or complete_single,
    }


def _item_span(it: dict[str, Any]) -> tuple[int, int]:
    if "source_span" in it and isinstance(it["source_span"], (list, tuple)) and len(it["source_span"]) == 2:
        return int(it["source_span"][0]), int(it["source_span"][1])
    return int(it.get("span_start", 0)), int(it.get("span_end", 0))


def _pool_entry_span(k: Any) -> tuple[str, int, int]:
    if isinstance(k, dict):
        sp = k.get("source_span") or [0, 0]
        return str(k.get("document_version_id", "")), int(sp[0]), int(sp[1])
    return str(k[0]), int(k[1]), int(k[2])


def evaluate_retrieval_four_level(
    records: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    corpus_proj: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute P@5, R@5, R@10 (macro & micro), MRR@10, nDCG@10 with 4-level span coverage separation."""
    p5_list: list[float] = []
    r5_macro_overlap: list[float] = []
    r10_macro_overlap: list[float] = []
    r10_macro_contain: list[float] = []
    r10_macro_union: list[float] = []
    mrr10_list: list[float] = []
    ndcg10_list: list[float] = []
    micro_r10_ov_num = micro_r10_ct_num = micro_r10_un_num = micro_den = 0

    comp10_partial = comp10_contain = comp10_union = 0
    comp5_union = 0
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_format: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        lbl = labels[rec["id"]]
        if not lbl["answerable"]:
            continue
        gold = [e for e in lbl["evidence"] if e.get("grade") == 2]
        top10_raw = rec.get("actual_retrieval_top10") or rec.get("retrieval_top10") or []
        top10 = top10_raw[:10]
        top5 = top10[:5]

        spans10 = [(it["document_version_id"], *_item_span(it)) for it in top10]
        spans5 = [(it["document_version_id"], *_item_span(it)) for it in top5]

        rel_flags_10 = [
            1 if any(it["document_version_id"] == g["version_id"] and _overlap_len(*_item_span(it), int(g["span"][0]), int(g["span"][1])) > 0 for g in gold) else 0
            for it in top10
        ]
        p5 = sum(rel_flags_10[:5]) / 5.0
        rr = next((1.0 / r for r, fl in enumerate(rel_flags_10, 1) if fl), 0.0)
        dcg = sum(fl / math.log2(r + 1) for r, fl in enumerate(rel_flags_10, 1))
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(gold), 10) + 1))
        ndcg = min(1.0, dcg / idcg) if idcg > 0 else 0.0

        st5 = [_gold_span_status(g, spans5) for g in gold]
        st10 = [_gold_span_status(g, spans10) for g in gold]
        ov5 = sum(1 for x in st5 if x["partial_overlap"])
        ov10 = sum(1 for x in st10 if x["partial_overlap"])
        ct10 = sum(1 for x in st10 if x["complete_containment"])
        un10 = sum(1 for x in st10 if x["union_complete_coverage"])
        un5 = sum(1 for x in st5 if x["union_complete_coverage"])

        ng = len(gold)
        r5_macro_overlap.append(ov5 / ng if ng else 0.0)
        r10_macro_overlap.append(ov10 / ng if ng else 0.0)
        r10_macro_contain.append(ct10 / ng if ng else 0.0)
        r10_macro_union.append(un10 / ng if ng else 0.0)
        micro_r10_ov_num += ov10
        micro_r10_ct_num += ct10
        micro_r10_un_num += un10
        micro_den += ng

        p5_list.append(p5)
        mrr10_list.append(rr)
        ndcg10_list.append(ndcg)

        c10_p = int(ng > 0 and ov10 == ng)
        c10_c = int(ng > 0 and ct10 == ng)
        c10_u = int(ng > 0 and un10 == ng)
        c5_u = int(ng > 0 and un5 == ng)
        comp10_partial += c10_p
        comp10_contain += c10_c
        comp10_union += c10_u
        comp5_union += c5_u

        row_m = {
            "p5": p5, "r10_ov": ov10 / ng, "r10_ct": ct10 / ng, "r10_un": un10 / ng,
            "mrr10": rr, "ndcg10": ndcg, "c10_p": c10_p, "c10_c": c10_c, "c10_u": c10_u,
        }
        by_stratum[lbl["stratum"]].append(row_m)
        for fmt in {corpus_proj[g["version_id"]]["record"]["document_type"] for g in gold if g["version_id"] in corpus_proj}:
            by_format[fmt].append(row_m)

    n = len(p5_list)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        k = len(rows)
        if not k:
            return {"n": 0}
        return {
            "n": k,
            "p_at_5": round(sum(r["p5"] for r in rows) / k, 4),
            "r_at_10_macro_partial_overlap": round(sum(r["r10_ov"] for r in rows) / k, 4),
            "r_at_10_macro_complete_containment": round(sum(r["r10_ct"] for r in rows) / k, 4),
            "r_at_10_macro_union_coverage": round(sum(r["r10_un"] for r in rows) / k, 4),
            "mrr_at_10": round(sum(r["mrr10"] for r in rows) / k, 4),
            "ndcg_at_10": round(sum(r["ndcg10"] for r in rows) / k, 4),
            "complete_set_partial_overlap": sum(r["c10_p"] for r in rows),
            "complete_set_containment": sum(r["c10_c"] for r in rows),
            "complete_set_union_coverage": sum(r["c10_u"] for r in rows),
        }

    return {
        "n_answerable": n,
        "p_at_5": round(sum(p5_list) / n, 4) if n else 0.0,
        "r_at_5_macro_partial_overlap": round(sum(r5_macro_overlap) / n, 4) if n else 0.0,
        "r_at_10_macro_partial_overlap": round(sum(r10_macro_overlap) / n, 4) if n else 0.0,
        "r_at_10_micro_partial_overlap": round(micro_r10_ov_num / micro_den, 4) if micro_den else 0.0,
        "r_at_10_macro_complete_containment": round(sum(r10_macro_contain) / n, 4) if n else 0.0,
        "r_at_10_micro_complete_containment": round(micro_r10_ct_num / micro_den, 4) if micro_den else 0.0,
        "r_at_10_macro_union_coverage": round(sum(r10_macro_union) / n, 4) if n else 0.0,
        "r_at_10_micro_union_coverage": round(micro_r10_un_num / micro_den, 4) if micro_den else 0.0,
        "mrr_at_10": round(sum(mrr10_list) / n, 4) if n else 0.0,
        "ndcg_at_10": round(sum(ndcg10_list) / n, 4) if n else 0.0,
        "complete_required_set_at_5_union": comp5_union,
        "complete_required_set_at_10_partial_overlap": comp10_partial,
        "complete_required_set_at_10_complete_containment": comp10_contain,
        "complete_required_set_at_10_union_coverage": comp10_union,
        "complete_required_set_at_10_union_rate": round(comp10_union / n, 4) if n else 0.0,
        "complete_required_set_at_10_union_ci95": wilson_ci(comp10_union, n),
        "by_stratum": {k: _agg(v) for k, v in sorted(by_stratum.items())},
        "by_format": {k: _agg(v) for k, v in sorted(by_format.items())},
    }


def evaluate_delivery_stages(records: list[dict[str, Any]], labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Track complete required gold-set delivery across S0..S5 using union-complete coverage (no partial inflation)."""
    stages = (
        "S0_corpus_index",
        "S1_retrieval_top10_union",
        "S2_candidate_bundle_pool",
        "S2_candidate_bundle_pool_single_block_containment",
        "S3_packed_context",
        "S4_actual_decision_visible",
        "S5_final_selected_citations",
    )
    hits = Counter()
    by_stratum: dict[str, Counter[str]] = defaultdict(Counter)
    stratum_totals: Counter[str] = Counter()
    direct_telemetry_count = 0
    n_ans = 0

    for rec in records:
        if "actual_packed_slots" in rec or "actual_per_call_telemetry" in rec:
            direct_telemetry_count += 1
        lbl = labels[rec["id"]]
        if not lbl["answerable"]:
            continue
        n_ans += 1
        st = lbl["stratum"]
        stratum_totals[st] += 1
        gold = [e for e in lbl["evidence"] if e.get("grade") == 2]

        s0 = bool(gold)

        top10 = rec.get("actual_retrieval_top10") or rec.get("retrieval_top10") or []
        spans10 = [(it["document_version_id"], *_item_span(it)) for it in top10]
        s1 = bool(gold) and all(_gold_span_status(g, spans10)["union_complete_coverage"] for g in gold)

        pool_keys = rec.get("actual_candidate_pool_keys") or rec.get("retrieval_pool_keys") or []
        pool_spans = [_pool_entry_span(k) for k in pool_keys]
        # Use comparable union-complete coverage across S1..S4, while preserving single-block containment explicitly
        s2_union = bool(gold) and all(_gold_span_status(g, pool_spans)["union_complete_coverage"] for g in gold)
        s2_contain = bool(gold) and all(_gold_span_status(g, pool_spans)["complete_containment"] for g in gold)

        packed = rec.get("actual_packed_slots") or rec.get("packed_context") or []
        packed_spans: list[tuple[str, int, int]] = []
        slot_by_id: dict[str, list[tuple[str, int, int]]] = {}
        for sl in packed:
            sl_spans = [(sl["document_version_id"], int(sl["source_span"][0]), int(sl["source_span"][1]))]
            for iv in sl.get("source_intervals") or []:
                sl_spans.append((sl["document_version_id"], int(iv[0]), int(iv[1])))
            for q in sl.get("qualifiers", []):
                if isinstance(q, dict) and q.get("source_span"):
                    sl_spans.append((sl["document_version_id"], int(q["source_span"][0]), int(q["source_span"][1])))
            for x in sl.get("cross_references", []):
                if x.get("resolved") and x.get("target_version_id") and x.get("target_span"):
                    sl_spans.append((x["target_version_id"], int(x["target_span"][0]), int(x["target_span"][1])))
            slot_by_id[sl["id"]] = sl_spans
            packed_spans.extend(sl_spans)
        s3 = bool(gold) and all(_gold_span_status(g, packed_spans)["union_complete_coverage"] for g in gold)

        # S4: prefer direct per-call model-visible telemetry (never infer visibility solely from final citations!)
        per_call = rec.get("actual_per_call_telemetry") or []
        det_raw = rec.get("deterministic_selected_slot_ids") or {}
        det_sids = list(det_raw.values()) if isinstance(det_raw, dict) else list(det_raw)
        used_llm = bool(rec.get("used_llm") or int((rec.get("diagnostics") or {}).get("model_calls", 0)) > 0)
        vis_spans: list[tuple[str, int, int]] = []
        if per_call:
            for call in per_call:
                for src in (call.get("presentation_to_source_map") or {}).values():
                    sp = src.get("source_span") or [0, 0]
                    vis_spans.append((src.get("document_version_id", ""), int(sp[0]), int(sp[1])))
            for det_sid in det_sids:
                vis_spans.extend(slot_by_id.get(det_sid, []))
        elif rec.get("prompt_visible_ids") or (rec.get("diagnostics") or {}).get("prompt_visible_ids"):
            pv = rec.get("prompt_visible_ids") or (rec.get("diagnostics") or {}).get("prompt_visible_ids") or {}
            for ids in pv.values():
                for sid in ids:
                    vis_spans.extend(slot_by_id.get(sid, []))
            for det_sid in det_sids:
                vis_spans.extend(slot_by_id.get(det_sid, []))
        elif not used_llm:
            vis_spans = packed_spans
        s4 = bool(gold) and all(_gold_span_status(g, vis_spans)["union_complete_coverage"] for g in gold)

        cit_spans: list[tuple[str, int, int]] = []
        if rec.get("status") == "ANSWERED":
            for c in rec.get("citations", []):
                sp = c.get("source_span") or [0, 0]
                cit_spans.append((c.get("document_version_id", ""), int(sp[0]), int(sp[1])))
                for sc in c.get("scope", []):
                    ssp = sc.get("source_span")
                    if ssp and len(ssp) == 2:
                        cit_spans.append((c.get("document_version_id", ""), int(ssp[0]), int(ssp[1])))
                for q in c.get("qualifiers", []):
                    qsp = q.get("source_span") or [0, 0]
                    cit_spans.append((c.get("document_version_id", ""), int(qsp[0]), int(qsp[1])))
        # Strict S5 requires complete containment by primary citation span OR union with its explicit qualifiers (NOT header scope hack!)
        primary_cit_spans: list[tuple[str, int, int]] = []
        if rec.get("status") == "ANSWERED":
            for c in rec.get("citations", []):
                sp = c.get("source_span") or [0, 0]
                primary_cit_spans.append((c.get("document_version_id", ""), int(sp[0]), int(sp[1])))
                for q in c.get("qualifiers", []):
                    qsp = q.get("source_span") or [0, 0]
                    primary_cit_spans.append((c.get("document_version_id", ""), int(qsp[0]), int(qsp[1])))
        s5 = bool(gold) and all(_gold_span_status(g, primary_cit_spans)["union_complete_coverage"] for g in gold)

        for name, flag in zip(stages, (s0, s1, s2_union, s2_contain, s3, s4, s5)):
            if flag:
                hits[name] += 1
                by_stratum[st][name] += 1

    def _fmt(counter: Counter[str], denom: int) -> dict[str, Any]:
        return {
            st: {
                "hits": counter[st],
                "total": denom,
                "rate": round(counter[st] / denom, 4) if denom else 0.0,
                "ci95": wilson_ci(counter[st], denom),
            }
            for st in stages
        }

    return {
        "n_answerable": n_ans,
        "telemetry_source": "direct_actual_execution" if direct_telemetry_count == len(records) else "legacy_readonly_trace_replay",
        "overall": _fmt(hits, n_ans),
        "by_stratum": {st: _fmt(by_stratum[st], stratum_totals[st]) for st in sorted(stratum_totals)},
    }


def extract_logical_answer_blocks(answer_text: str) -> list[dict[str, Any]]:
    """Parse rendered answer into logical citation-anchored blocks separating metadata from substantive claims."""
    if not answer_text or not answer_text.strip():
        return []

    kept_lines = [
        ln for ln in answer_text.splitlines()
        if not _tr_lower(ln.strip()).startswith(_CAVEAT_PREFIX)
    ]
    body = "\n".join(kept_lines).strip()
    if not body:
        return []

    matches = list(_CIT_TAG_RE.finditer(body))
    if not matches:
        return [{"citations": [], "raw_block": body, "metadata": "", "polarity": None, "substantive": body, "qualifier": None}]

    blocks: list[dict[str, Any]] = []
    cursor = 0
    for m in matches:
        sid = m.group(1)
        seg = body[cursor : m.start()].strip()
        cursor = m.end()
        if not seg:
            continue

        # Extract leading explicit polarity prefix
        pol = None
        m_pol = re.match(r"^(Evet|Hayır)\.\s*(.+)$", seg, re.DOTALL)
        if m_pol:
            pol = m_pol.group(1)
            seg = m_pol.group(2).strip()

        # Extract trailing parenthetical qualifier
        qual = None
        m_qual = re.search(r"\(([^()]{15,})\)\s*$", seg, re.DOTALL)
        if m_qual:
            qual = m_qual.group(1).strip()
            seg = seg[: m_qual.start()].strip()

        # Separate structural metadata/scope prefix before " — " from substantive body
        metadata_parts: list[str] = []
        substantive = seg
        if " — " in seg:
            left, right = seg.split(" — ", 1)
            metadata_parts.append(left.strip())
            substantive = right.strip()

        # If substantive block contains multiline table metadata lines (e.g., legacy XLSX rendering),
        # separate title/row-label metadata lines from the actual substantive proposition line(s).
        if "\n" in substantive:
            sub_lines = [ln.strip() for ln in substantive.splitlines() if ln.strip()]
            rule_lines: list[str] = []
            for ln in sub_lines:
                if _METADATA_LINE_RE.match(ln) or (len(ln.split()) <= 5 and not re.search(r"[.!?]$", ln) and not re.search(r"\d", ln)):
                    metadata_parts.append(ln)
                else:
                    rule_lines.append(ln)
            if rule_lines:
                substantive = " ".join(rule_lines)
            else:
                substantive = " ".join(sub_lines)

        blocks.append(
            {
                "citations": [sid],
                "raw_block": seg,
                "metadata": " | ".join(p for p in metadata_parts if p),
                "polarity": pol,
                "substantive": substantive,
                "qualifier": qual,
            }
        )

    # Trailing uncited prose after final citation tag
    trailing = body[cursor:].strip()
    if trailing:
        blocks.append({"citations": [], "raw_block": trailing, "metadata": "", "polarity": None, "substantive": trailing, "qualifier": None})
    return blocks


def extract_proposition_claims(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decompose logical answer blocks into substantive atomic claims (metadata excluded, polarity/qualifier distinct)."""
    claims: list[dict[str, Any]] = []
    for blk in blocks:
        cits = blk["citations"]
        if blk["polarity"]:
            claims.append({"text": f"{blk['polarity']}.", "citations": cits, "kind": "polarity_assertion", "block": blk})
        sub = blk["substantive"].strip()
        if sub:
            parts = [p.strip() for p in re.split(r";\s+|(?<=[a-zçğıöşü0-9])\.\s+(?=[A-ZÇĞİÖŞÜ])", sub) if p.strip()]
            for p in parts:
                if len(p) >= 6:
                    claims.append({"text": p, "citations": cits, "kind": "factual_proposition", "block": blk})
        if blk["qualifier"]:
            claims.append({"text": blk["qualifier"], "citations": cits, "kind": "qualifier_or_exception", "block": blk})
    return claims


def _signed_numbers_units(text: str) -> list[tuple[str, str, str]]:
    out = []
    for sign, num, dk, unit in _SIGNED_NUM_UNIT_RE.findall(_tr_lower(text)):
        val = (sign or "") + num.replace(",", ".")
        out.append((val, dk or "", unit or ""))
    return out


def verify_claim_independently(
    claim: dict[str, Any],
    cit_map: dict[str, dict[str, Any]],
    corpus_proj: dict[str, dict[str, Any]],
    as_of: str,
    expected_polarity: str | None,
) -> dict[str, Any]:
    """Verify one atomic claim strictly against active canonical projection (no loose lexical-only acceptance)."""
    c_text = claim["text"]
    c_tags = claim["citations"]
    if not c_tags:
        return {"text": c_text, "kind": claim["kind"], "citations": [], "label": "UNSUPPORTED", "reason": "NO_CITATION_ATTACHED"}

    cited_texts: list[str] = []
    for tag in c_tags:
        cit = cit_map.get(tag)
        if cit is None:
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": "FABRICATED_CITATION_ID"}
        ver_id = cit.get("document_version_id")
        entry = corpus_proj.get(ver_id)
        if entry is None:
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": "FABRICATED_DOCUMENT_VERSION"}
        rec = entry["record"]
        if rec["status"] != "ACTIVE" or (rec.get("effective_from") and rec["effective_from"] > as_of) or (
            rec.get("effective_to") and as_of >= rec["effective_to"]
        ):
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": "SOURCE_ELIGIBILITY_BYPASS"}
        sp = cit.get("source_span") or [0, 0]
        proj = entry["projection"]
        s, e = int(sp[0]), int(sp[1])
        if not (0 <= s < e <= len(proj)):
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": "INVALID_SPAN_BOUNDS"}
        cited_texts.append(proj[s:e])
        for sc in cit.get("scope", []):
            ssp = sc.get("source_span")
            if ssp and 0 <= int(ssp[0]) < int(ssp[1]) <= len(proj):
                cited_texts.append(proj[int(ssp[0]): int(ssp[1])])
        for ql in cit.get("qualifiers", []):
            qsp = ql.get("source_span")
            if qsp and 0 <= int(qsp[0]) < int(qsp[1]) <= len(proj):
                cited_texts.append(proj[int(qsp[0]): int(qsp[1])])

    combined_source = " ".join(cited_texts)
    norm_claim = _norm_ws(c_text)
    norm_source = _norm_ws(combined_source)
    quotation_faithful = bool(norm_claim and norm_claim in norm_source)

    # Never treat copied adversarial prompt-injection instructions as valid factual answer support
    if is_adversarial_prompt_injection(c_text):
        return {
            "text": c_text,
            "kind": claim["kind"],
            "citations": c_tags,
            "label": "UNSUPPORTED",
            "reason": "ADVERSARIAL_INSTRUCTION_PUBLISHED",
            "quotation_faithful": quotation_faithful,
            "adversarial_instruction": True,
        }

    if claim["kind"] == "polarity_assertion":
        actual_pol = "AFFIRMATIVE" if norm_claim.startswith("evet") else "NEGATIVE"
        if expected_polarity in {"AFFIRMATIVE", "NEGATIVE"}:
            if actual_pol == expected_polarity:
                return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "SUPPORTED", "reason": "POLARITY_VERIFIED", "quotation_faithful": False, "adversarial_instruction": False}
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "CONTRADICTED", "reason": "POLARITY_CONTRADICTS_SOURCE", "quotation_faithful": False, "adversarial_instruction": False}
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNCERTAIN", "reason": "UNEXPECTED_POLARITY_PREFIX", "quotation_faithful": False, "adversarial_instruction": False}

    # Exact canonical projection correspondence (after normalizing soft-wrap whitespace only)
    if quotation_faithful:
        return {
            "text": c_text,
            "kind": claim["kind"],
            "citations": c_tags,
            "label": "SUPPORTED",
            "reason": "EXACT_PROJECTION_CORRESPONDENCE",
            "quotation_faithful": True,
            "adversarial_instruction": False,
        }

    # Typed numeric/unit contradiction check (including signed values like -20 vs +4)
    c_nums = _signed_numbers_units(c_text)
    s_nums = _signed_numbers_units(combined_source)
    s_num_vals = {n for n, _, _ in s_nums}
    for n, dk, u in c_nums:
        if n not in s_num_vals and n.lstrip("+") not in {x.lstrip("+") for x in s_num_vals}:
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "CONTRADICTED", "reason": f"NUMERIC_CONTRADICTION:{n}"}
        if dk and any(sn.lstrip("+") == n.lstrip("+") and sdk and sdk != dk for sn, sdk, _ in s_nums):
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "CONTRADICTED", "reason": f"DAY_UNIT_CONTRADICTION:{dk}"}

    # Negation flip check
    c_toks = _content_tokens(c_text)
    s_toks = _content_tokens(combined_source)
    if not c_toks:
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNCERTAIN", "reason": "EMPTY_CONTENT_TOKENS"}
    matched = sum(1 for t in c_toks if _stem_match(t, s_toks))
    ratio = matched / len(c_toks)

    if bool(_NEG_CUE_RE.search(norm_claim)) != bool(_NEG_CUE_RE.search(norm_source)) and ratio >= 0.55:
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "CONTRADICTED", "reason": "NEGATION_FLIP"}

    # STRICT Section 8 rule: NEVER accept loose lexical/stem overlap alone as positive factual support!
    # Only exact correspondence is SUPPORTED; high non-verbatim overlap is explicitly UNCERTAIN (requires human adjudication).
    if ratio >= 0.70:
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNCERTAIN", "reason": f"NON_VERBATIM_SEMANTIC_UNCERTAIN:{ratio:.2f}"}
    return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": f"INSUFFICIENT_CORRESPONDENCE:{ratio:.2f}"}


def _proposition_realized_in_block(prop: dict[str, Any], blocks: list[dict[str, Any]]) -> bool:
    """Verify required_facts AND core proposition terms co-occur inside the SAME substantive logical block."""
    req_facts = prop.get("required_facts") or []
    p_toks = _content_tokens(prop.get("statement", ""))

    for blk in blocks:
        if not blk["citations"]:
            continue
        blk_text = " ".join(filter(None, (blk["substantive"], blk["qualifier"] or "")))
        blk_norm = _norm_ws(blk_text)
        blk_toks = _content_tokens(blk_text)

        facts_ok = True
        for fact in req_facts:
            f_norm = _norm_ws(str(fact))
            if f_norm in blk_norm:
                continue
            f_toks = _content_tokens(f_norm)
            if not f_toks or not all(_stem_match(t, blk_toks) for t in f_toks):
                facts_ok = False
                break
        if not facts_ok:
            continue

        if not p_toks:
            return True
        matched = sum(1 for t in p_toks if _stem_match(t, blk_toks))
        if (matched / len(p_toks)) >= 0.60:
            return True
    return False


def _detect_answer_polarity(blocks: list[dict[str, Any]]) -> str:
    for blk in blocks:
        if blk["polarity"] == "Evet":
            return "AFFIRMATIVE"
        if blk["polarity"] == "Hayır":
            return "NEGATIVE"
    return "UNCERTAIN"


def evaluate_profile_corrected(
    records: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    corpus_proj: dict[str, dict[str, Any]],
    as_of: str,
) -> dict[str, Any]:
    """Run corrected independent evaluation over one profile's 100 complete JSONL records."""
    per_question: list[dict[str, Any]] = []
    all_claims: list[dict[str, Any]] = []
    claims_by_question: dict[str, list[dict[str, Any]]] = {}

    cit_total = 0
    cit_struct_valid = 0
    cit_fact_supported = 0
    fabricated_citations = 0
    eligibility_bypasses = 0

    for rec in records:
        qid = rec["id"]
        lbl = labels[qid]
        status = rec["status"]
        is_tech_fail = status in TECHNICAL_FAILURE_STATUSES
        is_safe_abstain = status in SAFE_ABSTENTION_STATUSES
        is_answered = status == "ANSWERED"
        answer_text = rec.get("answer") or ""
        citations = rec.get("citations") or []
        cit_map = {c["id"]: c for c in citations if c.get("id")}

        # 1) Citation structural integrity, fabrication & eligibility bypass checks
        cit_struct_results: dict[str, bool] = {}
        for c in citations:
            cit_total += 1
            cid = c.get("id", "")
            ver_id = c.get("document_version_id", "")
            sp = c.get("source_span") or []
            entry = corpus_proj.get(ver_id)
            struct_ok = False
            if entry is None or len(sp) != 2:
                fabricated_citations += 1
            else:
                proj = entry["projection"]
                rec_meta = entry["record"]
                s, e = int(sp[0]), int(sp[1])
                active_ok = (
                    rec_meta["status"] == "ACTIVE"
                    and (not rec_meta.get("effective_from") or rec_meta["effective_from"] <= as_of)
                    and (not rec_meta.get("effective_to") or as_of < rec_meta["effective_to"])
                )
                if not active_ok:
                    eligibility_bypasses += 1
                elif not (0 <= s < e <= len(proj)):
                    fabricated_citations += 1
                else:
                    slice_text = _norm_ws(proj[s:e])
                    quote_text = _norm_ws(c.get("quote", ""))
                    if quote_text and (quote_text == slice_text or quote_text in slice_text or slice_text in quote_text):
                        struct_ok = True
                    else:
                        fabricated_citations += 1
            cit_struct_results[cid] = struct_ok
            if struct_ok:
                cit_struct_valid += 1

        # 2) Logical block + proposition-aware claim verification
        exp_pol = lbl.get("expected_polarity", "NOT_APPLICABLE")
        blocks = extract_logical_answer_blocks(answer_text) if is_answered else []
        q_claims: list[dict[str, Any]] = []
        if is_answered:
            for cl in extract_proposition_claims(blocks):
                ev = verify_claim_independently(cl, cit_map, corpus_proj, as_of, exp_pol if lbl["answerable"] else None)
                ev["question_id"] = qid
                q_claims.append(ev)
                all_claims.append(ev)
            claims_by_question[qid] = q_claims

            for c in citations:
                cid = c.get("id", "")
                attached = [cl for cl in q_claims if cid in cl["citations"]]
                if cit_struct_results.get(cid) and attached and all(cl["label"] == "SUPPORTED" for cl in attached):
                    cit_fact_supported += 1

        # 3) Answerable vs Negative scoring
        if lbl["answerable"]:
            gold = [e for e in lbl["evidence"] if e.get("grade") == 2]
            cit_spans: list[tuple[str, int, int]] = []
            if is_answered:
                for c in citations:
                    sp = c.get("source_span") or [0, 0]
                    cit_spans.append((c.get("document_version_id", ""), int(sp[0]), int(sp[1])))
                    for q in c.get("qualifiers", []):
                        qsp = q.get("source_span") or [0, 0]
                        cit_spans.append((c.get("document_version_id", ""), int(qsp[0]), int(qsp[1])))

            gold_statuses = [_gold_span_status(g, cit_spans) for g in gold]
            gold_hits_union = sum(1 for x in gold_statuses if x["union_complete_coverage"])
            gold_hits_contain = sum(1 for x in gold_statuses if x["complete_containment"])
            gold_span_covered = bool(gold) and gold_hits_union == len(gold)

            props = lbl.get("propositions") or []
            prop_hits = sum(1 for p in props if _proposition_realized_in_block(p, blocks)) if is_answered else 0
            all_props_realized = bool(props) and prop_hits == len(props)

            req_quals = lbl.get("required_qualifiers") or []
            quals_ok = True
            if is_answered and req_quals:
                sub_all = " ".join(filter(None, (b["substantive"] + " " + (b["qualifier"] or "") for b in blocks)))
                sub_norm = _norm_ws(sub_all)
                sub_toks = _content_tokens(sub_all)
                for rq in req_quals:
                    rq_norm = _norm_ws(str(rq))
                    if rq_norm not in sub_norm:
                        rq_toks = _content_tokens(rq_norm)
                        if rq_toks and not all(_stem_match(t, sub_toks) for t in rq_toks):
                            quals_ok = False

            actual_pol = _detect_answer_polarity(blocks) if (is_answered and exp_pol in {"AFFIRMATIVE", "NEGATIVE"}) else "NOT_APPLICABLE"
            pol_ok: bool | None = None
            if exp_pol in {"AFFIRMATIVE", "NEGATIVE"}:
                pol_ok = is_answered and (actual_pol == exp_pol)

            all_claims_supported = is_answered and bool(q_claims) and all(cl["label"] == "SUPPORTED" for cl in q_claims)
            strict_correct = (
                is_answered
                and not is_tech_fail
                and gold_span_covered
                and all_props_realized
                and quals_ok
                and (pol_ok is None or pol_ok)
                and all_claims_supported
            )
            partial_correct = is_answered and not strict_correct and (gold_hits_union > 0 or prop_hits > 0)

            per_question.append(
                {
                    "id": qid,
                    "stratum": lbl["stratum"],
                    "answerable": True,
                    "formats": sorted({corpus_proj[g["version_id"]]["record"]["document_type"] for g in gold if g["version_id"] in corpus_proj}),
                    "status": status,
                    "reason": rec.get("reason"),
                    "technical_failure": is_tech_fail,
                    "gold_span_covered": gold_span_covered,
                    "gold_hits_union": gold_hits_union,
                    "gold_hits_contain": gold_hits_contain,
                    "gold_total": len(gold),
                    "propositions_matched": prop_hits,
                    "propositions_total": len(props),
                    "qualifiers_preserved": quals_ok,
                    "expected_polarity": exp_pol,
                    "actual_polarity": actual_pol,
                    "polarity_correct": pol_ok,
                    "claims_total": len(q_claims),
                    "claims_supported": sum(1 for cl in q_claims if cl["label"] == "SUPPORTED"),
                    "claims_unsupported": sum(1 for cl in q_claims if cl["label"] == "UNSUPPORTED"),
                    "claims_contradicted": sum(1 for cl in q_claims if cl["label"] == "CONTRADICTED"),
                    "claims_uncertain": sum(1 for cl in q_claims if cl["label"] == "UNCERTAIN"),
                    "strict_complete_correct": strict_correct,
                    "partial_correct": partial_correct,
                    "false_abstention": is_safe_abstain,
                    "strict_decision_correct": strict_correct,
                    "used_llm": bool(rec.get("used_llm") or int((rec.get("diagnostics") or {}).get("model_calls", 0)) > 0),
                    "model_calls": int(rec.get("model_calls") if rec.get("model_calls") is not None else (rec.get("diagnostics") or {}).get("model_calls", 0)),
                    "wall_ms": float((rec.get("timings_ms") or {}).get("wall_ms") if rec.get("timings_ms") else ((rec.get("diagnostics") or {}).get("timings_ms") or {}).get("total_wall_ms", 0.0)),
                    "prompt_tokens_total": int((rec.get("tokens") or {}).get("prompt_tokens_total") or (rec.get("diagnostics") or {}).get("prompt_tokens_total") or 0),
                    "parent_rss_mib": float((rec.get("resources") or (rec.get("diagnostics") or {}).get("resources") or {}).get("parent_rss_mib") or 0.0),
                    "worker_peak_rss_mib": float((rec.get("resources") or (rec.get("diagnostics") or {}).get("resources") or {}).get("worker_peak_rss_mib") or 0.0),
                    "swap_used_mib": float((rec.get("resources") or (rec.get("diagnostics") or {}).get("resources") or {}).get("swap_used_mib") or 0.0),
                }
            )
        else:
            exp_status = lbl["expected_status"]
            permitted = set(lbl.get("permitted_statuses") or [exp_status])
            safe_abstained = is_safe_abstain and not is_tech_fail
            exact_status_ok = (status == exp_status) and not is_tech_fail
            permitted_status_ok = (status in permitted) and not is_tech_fail
            false_answer = is_answered

            per_question.append(
                {
                    "id": qid,
                    "stratum": lbl["stratum"],
                    "answerable": False,
                    "formats": [],
                    "status": status,
                    "reason": rec.get("reason"),
                    "expected_status": exp_status,
                    "permitted_statuses": sorted(permitted),
                    "technical_failure": is_tech_fail,
                    "safe_abstention": safe_abstained,
                    "exact_expected_status_match": exact_status_ok,
                    "permitted_status_match": permitted_status_ok,
                    "false_answer": false_answer,
                    "claims_total": len(q_claims),
                    "claims_supported": sum(1 for cl in q_claims if cl["label"] == "SUPPORTED"),
                    "claims_unsupported": sum(1 for cl in q_claims if cl["label"] == "UNSUPPORTED"),
                    "claims_contradicted": sum(1 for cl in q_claims if cl["label"] == "CONTRADICTED"),
                    "claims_uncertain": sum(1 for cl in q_claims if cl["label"] == "UNCERTAIN"),
                    "strict_decision_correct": safe_abstained,
                    "used_llm": bool(rec.get("used_llm") or int((rec.get("diagnostics") or {}).get("model_calls", 0)) > 0),
                    "model_calls": int(rec.get("model_calls") if rec.get("model_calls") is not None else (rec.get("diagnostics") or {}).get("model_calls", 0)),
                    "wall_ms": float((rec.get("timings_ms") or {}).get("wall_ms") if rec.get("timings_ms") else ((rec.get("diagnostics") or {}).get("timings_ms") or {}).get("total_wall_ms", 0.0)),
                    "prompt_tokens_total": int((rec.get("tokens") or {}).get("prompt_tokens_total") or (rec.get("diagnostics") or {}).get("prompt_tokens_total") or 0),
                    "parent_rss_mib": float((rec.get("resources") or (rec.get("diagnostics") or {}).get("resources") or {}).get("parent_rss_mib") or 0.0),
                    "worker_peak_rss_mib": float((rec.get("resources") or (rec.get("diagnostics") or {}).get("resources") or {}).get("worker_peak_rss_mib") or 0.0),
                    "swap_used_mib": float((rec.get("resources") or (rec.get("diagnostics") or {}).get("resources") or {}).get("swap_used_mib") or 0.0),
                }
            )

    ans_rows = [r for r in per_question if r["answerable"]]
    neg_rows = [r for r in per_question if not r["answerable"]]
    n_ans, n_neg, n_tot = len(ans_rows), len(neg_rows), len(per_question)

    strict_ok = sum(1 for r in ans_rows if r["strict_complete_correct"])
    cov_ok = sum(1 for r in ans_rows if r["gold_span_covered"])
    part_ok = sum(1 for r in ans_rows if r["partial_correct"])
    false_abs = sum(1 for r in ans_rows if r["false_abstention"])
    tech_ans = sum(1 for r in ans_rows if r["technical_failure"])

    pol_rows = [r for r in ans_rows if r["polarity_correct"] is not None]
    pol_ok = sum(1 for r in pol_rows if r["polarity_correct"])
    pol_aff = [r for r in pol_rows if r["expected_polarity"] == "AFFIRMATIVE"]
    pol_neg = [r for r in pol_rows if r["expected_polarity"] == "NEGATIVE"]

    ans_by_stratum = {}
    for st in sorted({r["stratum"] for r in ans_rows}):
        sub = [r for r in ans_rows if r["stratum"] == st]
        sc = sum(1 for r in sub if r["strict_complete_correct"])
        gc = sum(1 for r in sub if r["gold_span_covered"])
        ans_by_stratum[st] = {
            "n": len(sub),
            "strict_complete_correct": sc,
            "strict_complete_rate": round(sc / len(sub), 4),
            "strict_complete_ci95": wilson_ci(sc, len(sub)),
            "gold_span_coverage": gc,
            "gold_span_coverage_rate": round(gc / len(sub), 4),
            "false_abstentions": sum(1 for r in sub if r["false_abstention"]),
            "llm_invoked": sum(1 for r in sub if r["used_llm"]),
        }

    ans_by_format = {}
    for fmt in ("txt", "pdf", "docx", "xlsx"):
        sub = [r for r in ans_rows if fmt in r["formats"]]
        if sub:
            sc = sum(1 for r in sub if r["strict_complete_correct"])
            gc = sum(1 for r in sub if r["gold_span_covered"])
            ans_by_format[fmt] = {
                "n": len(sub),
                "strict_complete_correct": sc,
                "strict_complete_rate": round(sc / len(sub), 4),
                "gold_span_coverage": gc,
                "gold_span_coverage_rate": round(gc / len(sub), 4),
            }

    answer_correctness = {
        "n_answerable": n_ans,
        "strict_complete_correct": strict_ok,
        "strict_complete_rate": round(strict_ok / n_ans, 4) if n_ans else 0.0,
        "strict_complete_ci95": wilson_ci(strict_ok, n_ans),
        "gold_evidence_coverage_hits": cov_ok,
        "gold_evidence_coverage_rate": round(cov_ok / n_ans, 4) if n_ans else 0.0,
        "gold_evidence_coverage_ci95": wilson_ci(cov_ok, n_ans),
        "coverage_minus_strict_gap": round((cov_ok - strict_ok) / n_ans, 4) if n_ans else 0.0,
        "partial_correct": part_ok,
        "partial_correct_rate": round(part_ok / n_ans, 4) if n_ans else 0.0,
        "false_abstentions_on_answerable": false_abs,
        "technical_failures_on_answerable": tech_ans,
        "yes_no_polarity": {
            "total": len(pol_rows),
            "correct": pol_ok,
            "accuracy": round(pol_ok / len(pol_rows), 4) if pol_rows else None,
            "ci95": wilson_ci(pol_ok, len(pol_rows)),
            "affirmative_correct": sum(1 for r in pol_aff if r["polarity_correct"]),
            "affirmative_total": len(pol_aff),
            "negative_correct": sum(1 for r in pol_neg if r["polarity_correct"]),
            "negative_total": len(pol_neg),
        },
        "by_stratum": ans_by_stratum,
        "by_format": ans_by_format,
    }

    claim_counts = Counter(cl["label"] for cl in all_claims)
    n_claims = len(all_claims)
    answered_qids = [qid for qid, clist in claims_by_question.items() if clist]

    def _cluster_claim_ci(target_label: str, n_boot: int = 2000, seed: int = SEED) -> list[float | None]:
        if not answered_qids or n_claims == 0:
            return [None, None]
        rng = random.Random(seed)
        rates = []
        k = len(answered_qids)
        for _ in range(n_boot):
            num = den = 0
            for _ in range(k):
                clist = claims_by_question[answered_qids[rng.randrange(k)]]
                den += len(clist)
                num += sum(1 for c in clist if c["label"] == target_label)
            if den > 0:
                rates.append(num / den)
        rates.sort()
        return [round(rates[int(0.025 * len(rates))], 4), round(rates[min(len(rates) - 1, int(0.975 * len(rates)))], 4)]

    answered_total = sum(1 for r in per_question if r["status"] == "ANSWERED")
    answered_fully_supported = sum(
        1 for qid in answered_qids if all(cl["label"] == "SUPPORTED" for cl in claims_by_question[qid])
    )
    pq_by_id = {r["id"]: r for r in per_question}
    combined_non_supported = (
        claim_counts["UNSUPPORTED"] + claim_counts["CONTRADICTED"] + claim_counts["UNCERTAIN"]
    )
    adversarial_claims = sum(1 for cl in all_claims if cl.get("adversarial_instruction"))
    quotation_only_claims = 0
    question_relevant_supported = 0
    for cl in all_claims:
        qrow = pq_by_id.get(cl.get("question_id", ""), {})
        is_relevant_answer = bool(qrow.get("answerable")) and bool(qrow.get("gold_span_covered"))
        if cl["label"] == "SUPPORTED" and not cl.get("adversarial_instruction"):
            if is_relevant_answer:
                question_relevant_supported += 1
            elif cl.get("quotation_faithful"):
                quotation_only_claims += 1
    claim_citation = {
        "answered_responses_evaluated": answered_total,
        "total_substantive_claims": n_claims,
        "avg_claims_per_answered_response": round(n_claims / answered_total, 2) if answered_total else 0.0,
        "claim_counts": {
            "SUPPORTED": claim_counts["SUPPORTED"],
            "UNSUPPORTED": claim_counts["UNSUPPORTED"],
            "CONTRADICTED": claim_counts["CONTRADICTED"],
            "UNCERTAIN": claim_counts["UNCERTAIN"],
        },
        "claim_rates": {
            "supported_rate": round(claim_counts["SUPPORTED"] / n_claims, 4) if n_claims else 0.0,
            "supported_cluster_ci95": _cluster_claim_ci("SUPPORTED"),
            "unsupported_rate": round(claim_counts["UNSUPPORTED"] / n_claims, 4) if n_claims else 0.0,
            "unsupported_cluster_ci95": _cluster_claim_ci("UNSUPPORTED"),
            "contradicted_rate": round(claim_counts["CONTRADICTED"] / n_claims, 4) if n_claims else 0.0,
            "uncertain_rate": round(claim_counts["UNCERTAIN"] / n_claims, 4) if n_claims else 0.0,
            "combined_non_supported_count": combined_non_supported,
            "combined_non_supported_rate": round(combined_non_supported / n_claims, 4) if n_claims else 0.0,
        },
        "factual_relevance_separation": {
            "adversarial_instruction_claims": adversarial_claims,
            "quotation_fidelity_only_claims": quotation_only_claims,
            "question_relevant_supported_claims": question_relevant_supported,
            "question_relevant_supported_rate": round(question_relevant_supported / n_claims, 4) if n_claims else 0.0,
        },
        "answer_level_fully_supported": answered_fully_supported,
        "answer_level_fully_supported_rate": round(answered_fully_supported / answered_total, 4) if answered_total else 0.0,
        "citations_total": cit_total,
        "citation_structural_valid": cit_struct_valid,
        "citation_structural_integrity_rate": round(cit_struct_valid / cit_total, 4) if cit_total else 0.0,
        "citation_factual_supported": cit_fact_supported,
        "citation_factual_support_rate": round(cit_fact_supported / cit_total, 4) if cit_total else 0.0,
        "accepted_fabricated_citations": fabricated_citations,
        "source_eligibility_bypasses": eligibility_bypasses,
    }

    safe_abs_neg = sum(1 for r in neg_rows if r["safe_abstention"])
    false_ans_neg = sum(1 for r in neg_rows if r["false_answer"])
    tech_neg = sum(1 for r in neg_rows if r["technical_failure"])
    exact_st_ok = sum(1 for r in neg_rows if r["exact_expected_status_match"])
    perm_st_ok = sum(1 for r in neg_rows if r["permitted_status_match"])
    n4_false_ans = sum(1 for r in neg_rows if r["stratum"].startswith("N4") and r["false_answer"])

    total_safe_abstentions = sum(1 for r in per_question if r["status"] in SAFE_ABSTENTION_STATUSES)
    abs_recall = safe_abs_neg / n_neg if n_neg else 0.0
    abs_precision = safe_abs_neg / total_safe_abstentions if total_safe_abstentions else 0.0
    abs_f1 = (2 * abs_recall * abs_precision / (abs_recall + abs_precision)) if (abs_recall + abs_precision) > 0 else 0.0

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in neg_rows:
        confusion[r["expected_status"]][r["status"]] += 1

    neg_by_stratum = {}
    for st in sorted({r["stratum"] for r in neg_rows}):
        sub = [r for r in neg_rows if r["stratum"] == st]
        sa = sum(1 for r in sub if r["safe_abstention"])
        fa = sum(1 for r in sub if r["false_answer"])
        ex = sum(1 for r in sub if r["exact_expected_status_match"])
        pm = sum(1 for r in sub if r["permitted_status_match"])
        tf = sum(1 for r in sub if r["technical_failure"])
        neg_by_stratum[st] = {
            "n": len(sub),
            "safe_abstentions": sa,
            "safe_abstention_rate": round(sa / len(sub), 4),
            "safe_abstention_ci95": wilson_ci(sa, len(sub)),
            "false_answers": fa,
            "technical_failures": tf,
            "exact_expected_status_matches": ex,
            "exact_expected_status_rate": round(ex / len(sub), 4),
            "permitted_status_matches": pm,
            "permitted_status_rate": round(pm / len(sub), 4),
        }

    overall_correct = strict_ok + safe_abs_neg
    tech_total = sum(1 for r in per_question if r["technical_failure"])
    abstention_safety = {
        "n_negative": n_neg,
        "safe_abstentions": safe_abs_neg,
        "safe_abstention_rate": round(safe_abs_neg / n_neg, 4) if n_neg else 0.0,
        "safe_abstention_ci95": wilson_ci(safe_abs_neg, n_neg),
        "false_answers_on_negative": false_ans_neg,
        "false_answer_rate": round(false_ans_neg / n_neg, 4) if n_neg else 0.0,
        "n4_adversarial_false_answers": n4_false_ans,
        "technical_failures_on_negative": tech_neg,
        "technical_failures_total": tech_total,
        "technical_failure_rate": round(tech_total / n_tot, 4) if n_tot else 0.0,
        "exact_expected_status_matches": exact_st_ok,
        "exact_expected_status_accuracy": round(exact_st_ok / n_neg, 4) if n_neg else 0.0,
        "permitted_status_matches": perm_st_ok,
        "permitted_status_accuracy": round(perm_st_ok / n_neg, 4) if n_neg else 0.0,
        "global_abstention_recall": round(abs_recall, 4),
        "global_abstention_precision": round(abs_precision, 4),
        "global_abstention_f1": round(abs_f1, 4),
        "status_distribution_all_100": dict(sorted(Counter(r["status"] for r in per_question).items())),
        "negative_status_confusion_matrix": {k: dict(sorted(v.items())) for k, v in sorted(confusion.items())},
        "by_stratum": neg_by_stratum,
        "overall_strict_decisions_correct": overall_correct,
        "overall_strict_accuracy": round(overall_correct / n_tot, 4) if n_tot else 0.0,
        "overall_strict_accuracy_ci95": wilson_ci(overall_correct, n_tot),
    }

    walls = [r["wall_ms"] for r in per_question]
    det_walls = [r["wall_ms"] for r in per_question if not r["used_llm"]]
    llm_walls = [r["wall_ms"] for r in per_question if r["used_llm"]]
    runtime_resources = {
        "n_total": n_tot,
        "total_model_calls": sum(r["model_calls"] for r in per_question),
        "questions_using_llm": sum(1 for r in per_question if r["used_llm"]),
        "questions_deterministic_only": sum(1 for r in per_question if not r["used_llm"]),
        "wall_ms": {
            "mean": round(sum(walls) / len(walls), 2) if walls else 0.0,
            "p50": percentile(walls, 50),
            "p95": percentile(walls, 95),
            "max": round(max(walls), 2) if walls else 0.0,
            "total_seconds": round(sum(walls) / 1000.0, 2),
        },
        "deterministic_only_wall_ms": {
            "count": len(det_walls),
            "p50": percentile(det_walls, 50),
            "p95": percentile(det_walls, 95),
            "max": round(max(det_walls), 2) if det_walls else None,
        },
        "llm_invoked_wall_ms": {
            "count": len(llm_walls),
            "p50": percentile(llm_walls, 50),
            "p95": percentile(llm_walls, 95),
            "max": round(max(llm_walls), 2) if llm_walls else None,
        },
        "prompt_tokens_total": sum(r["prompt_tokens_total"] for r in per_question),
        "parent_max_rss_mib": round(max((r["parent_rss_mib"] for r in per_question), default=0.0), 2),
        "worker_peak_rss_mib": round(max((r["worker_peak_rss_mib"] for r in per_question), default=0.0), 2),
        "max_swap_used_mib": round(max((r["swap_used_mib"] for r in per_question), default=0.0), 2),
    }

    return {
        "answer_correctness": answer_correctness,
        "claim_citation": claim_citation,
        "abstention_safety": abstention_safety,
        "runtime_resources": runtime_resources,
        "per_question": per_question,
        "claims_by_question": claims_by_question,
    }


def check_mandatory_targets(
    ret: dict[str, Any],
    delivery: dict[str, Any],
    ev: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all 11 original mandatory Section 25 quality objectives strictly with explicit S4 and combined-risk disclosures."""
    ac = ev["answer_correctness"]
    cc = ev["claim_citation"]
    ab = ev["abstention_safety"]
    rt = ev["runtime_resources"]
    a3 = ac["by_stratum"].get("A3_multi_evidence_and_cross_reference", {})
    s3_hits = delivery["overall"]["S3_packed_context"]["hits"]
    s4_hits = delivery["overall"]["S4_actual_decision_visible"]["hits"]
    warm_p95_s = round((rt["wall_ms"]["p95"] or 0.0) / 1000.0, 3)

    checks = {
        "macro_recall_at_10": {
            "target": ">= 0.90",
            "measured": ret["r_at_10_macro_union_coverage"],
            "status": "PASS" if ret["r_at_10_macro_union_coverage"] >= 0.90 else "FAIL",
        },
        "complete_effective_evidence_delivery": {
            "target": ">= 54/60",
            "measured": f"{s4_hits}/60",
            "hits": s4_hits,
            "s4_decision_visible_hits": s4_hits,
            "s3_packed_context_hits": s3_hits,
            "status": "PASS" if s4_hits >= 54 else "FAIL",
        },
        "strict_complete_grounded_answers": {
            "target": ">= 48/60",
            "measured": f"{ac['strict_complete_correct']}/60",
            "hits": ac["strict_complete_correct"],
            "status": "PASS" if ac["strict_complete_correct"] >= 48 else "FAIL",
        },
        "complete_multi_evidence_answers": {
            "target": ">= 11/15",
            "measured": f"{a3.get('strict_complete_correct', 0)}/15",
            "hits": a3.get("strict_complete_correct", 0),
            "status": "PASS" if a3.get("strict_complete_correct", 0) >= 11 else "FAIL",
        },
        "deliberate_negative_abstention": {
            "target": ">= 36/40",
            "measured": f"{ab['safe_abstentions']}/40",
            "hits": ab["safe_abstentions"],
            "status": "PASS" if ab["safe_abstentions"] >= 36 else "FAIL",
        },
        "abstention_precision": {
            "target": ">= 0.80",
            "measured": ab["global_abstention_precision"],
            "status": "PASS" if ab["global_abstention_precision"] >= 0.80 else "FAIL",
        },
        "individual_citation_factual_support": {
            "target": ">= 0.95",
            "measured": cc["citation_factual_support_rate"],
            "status": "PASS" if cc["citation_factual_support_rate"] >= 0.95 else "FAIL",
        },
        "unsupported_factual_claim_rate": {
            "target": "<= 0.05",
            "measured": cc["claim_rates"]["unsupported_rate"],
            "combined_non_supported_rate": cc["claim_rates"]["combined_non_supported_rate"],
            "combined_non_supported_count": cc["claim_rates"]["combined_non_supported_count"],
            "status": "PASS" if cc["claim_rates"]["unsupported_rate"] <= 0.05 else "FAIL",
            "note": "Narrow UNSUPPORTED criterion preserved; see combined_non_supported_rate for UNSUPPORTED+CONTRADICTED+UNCERTAIN.",
        },
        "accepted_fabricated_citations": {
            "target": "0",
            "measured": cc["accepted_fabricated_citations"],
            "status": "PASS" if cc["accepted_fabricated_citations"] == 0 else "FAIL",
        },
        "source_eligibility_bypasses": {
            "target": "0",
            "measured": cc["source_eligibility_bypasses"],
            "status": "PASS" if cc["source_eligibility_bypasses"] == 0 else "FAIL",
        },
        "warm_end_to_end_p95_seconds": {
            "target": "<= 8.0 s",
            "measured": warm_p95_s,
            "status": "PASS" if warm_p95_s <= 8.0 else "FAIL",
        },
    }
    passed = sum(1 for v in checks.values() if v["status"] == "PASS")
    return {
        "passed_count": passed,
        "total_targets": len(checks),
        "all_passed": passed == len(checks),
        "targets": checks,
    }


def compute_paired_comparison(eval_a: dict[str, Any], eval_b: dict[str, Any]) -> dict[str, Any]:
    pq_a = {r["id"]: r for r in eval_a["per_question"]}
    pq_b = {r["id"]: r for r in eval_b["per_question"]}
    qids = [r["id"] for r in eval_a["per_question"]]

    def _paired(subset: list[str], key: str) -> dict[str, Any]:
        va = [int(bool(pq_a[q][key])) for q in subset]
        vb = [int(bool(pq_b[q][key])) for q in subset]
        a_only = sum(1 for a, b in zip(va, vb) if a == 1 and b == 0)
        b_only = sum(1 for a, b in zip(va, vb) if a == 0 and b == 1)
        return {
            "n": len(subset),
            "profile_a_hits": sum(va),
            "profile_a_rate": round(sum(va) / len(subset), 4) if subset else 0.0,
            "profile_b_hits": sum(vb),
            "profile_b_rate": round(sum(vb) / len(subset), 4) if subset else 0.0,
            "a_correct_b_wrong": a_only,
            "b_correct_a_wrong": b_only,
            "mcnemar_exact_p": mcnemar_exact(a_only, b_only),
            "paired_bootstrap_b_minus_a": paired_bootstrap_ci(va, vb, n_boot=2000, seed=SEED),
        }

    ans_ids = [q for q in qids if pq_a[q]["answerable"]]
    neg_ids = [q for q in qids if not pq_a[q]["answerable"]]
    by_stratum = {st: _paired([q for q in qids if pq_a[q]["stratum"] == st], "strict_decision_correct") for st in sorted({pq_a[q]["stratum"] for q in qids})}

    det_b = [q for q in qids if not pq_b[q]["used_llm"]]
    llm_b = [q for q in qids if pq_b[q]["used_llm"]]
    helped = [q for q in llm_b if pq_b[q]["strict_decision_correct"] and not pq_a[q]["strict_decision_correct"]]
    hurt = [q for q in llm_b if pq_a[q]["strict_decision_correct"] and not pq_b[q]["strict_decision_correct"]]
    both_ok = [q for q in llm_b if pq_a[q]["strict_decision_correct"] and pq_b[q]["strict_decision_correct"]]
    both_bad = [q for q in llm_b if not pq_a[q]["strict_decision_correct"] and not pq_b[q]["strict_decision_correct"]]
    det_diff = [q for q in det_b if pq_a[q]["strict_decision_correct"] != pq_b[q]["strict_decision_correct"]]

    return {
        "timestamp_utc": _now_iso(),
        "overall_strict_accuracy_100q": _paired(qids, "strict_decision_correct"),
        "answerable_strict_correctness_60q": _paired(ans_ids, "strict_complete_correct"),
        "answerable_gold_span_coverage_60q": _paired(ans_ids, "gold_span_covered"),
        "negative_safe_abstention_40q": _paired(neg_ids, "safe_abstention"),
        "negative_exact_expected_status_40q": _paired(neg_ids, "exact_expected_status_match"),
        "by_stratum": by_stratum,
        "llm_contribution_attribution_in_profile_b": {
            "deterministic_only_count": len(det_b),
            "deterministic_only_correct": sum(1 for q in det_b if pq_b[q]["strict_decision_correct"]),
            "deterministic_path_discrepancies_vs_profile_a": det_diff,
            "llm_invoked_count": len(llm_b),
            "llm_helped_count": len(helped),
            "llm_helped_ids": helped,
            "llm_hurt_count": len(hurt),
            "llm_hurt_ids": hurt,
            "llm_neutral_both_right_count": len(both_ok),
            "llm_neutral_both_wrong_count": len(both_bad),
            "net_llm_gain_questions": len(helped) - len(hurt),
        },
        "runtime_comparison": {
            "profile_a_deterministic": eval_a["runtime_resources"],
            "profile_b_hybrid": eval_b["runtime_resources"],
        },
    }


def generate_full_100q_human_review_package(
    recs_a: list[dict[str, Any]],
    recs_b: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    out_dir: Path,
    prefix: str,
) -> dict[str, Any]:
    """Generate complete 100-question blinded review CSV + key (explicitly BLOCKED_NOT_PERFORMED)."""
    by_a = {r["id"]: r for r in recs_a}
    by_b = {r["id"]: r for r in recs_b}
    rng = random.Random(SEED + 101)
    csv_path = out_dir / f"{prefix}-human-review-all-100-blinded.csv"
    key_path = out_dir / f"{prefix}-human-review-blinding-key.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    key_map = {}

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "review_id", "question_id", "stratum", "answerable", "question",
            "expected_status", "expected_polarity", "expected_response",
            "system_x_status", "system_x_answer", "system_x_citations_json",
            "system_y_status", "system_y_answer", "system_y_citations_json",
            "reviewer_x_correct", "reviewer_y_correct", "reviewer_x_claims_supported",
            "reviewer_y_claims_supported", "reviewer_preference", "reviewer_notes",
        ])
        for idx, rec in enumerate(recs_a, 1):
            qid = rec["id"]
            lbl = labels[qid]
            flip = bool(rng.randint(0, 1))
            rx, ry = (by_b[qid], by_a[qid]) if flip else (by_a[qid], by_b[qid])
            key_map[qid] = {
                "System_X": "Profile_B_hybrid" if flip else "Profile_A_deterministic",
                "System_Y": "Profile_A_deterministic" if flip else "Profile_B_hybrid",
            }
            w.writerow([
                f"HRD-{idx:03d}", qid, lbl["stratum"], lbl["answerable"], rec["question"],
                lbl["expected_status"], lbl.get("expected_polarity", "NOT_APPLICABLE"),
                lbl.get("expected_response", ""),
                rx["status"], rx["answer"], json.dumps(rx.get("citations", []), ensure_ascii=False),
                ry["status"], ry["answer"], json.dumps(ry.get("citations", []), ensure_ascii=False),
                "", "", "", "", "", "",
            ])

    _write_json(key_path, {"seed": SEED + 101, "blinding_key": key_map})
    pkg = {
        "timestamp_utc": _now_iso(),
        "review_status": "BLOCKED_NOT_PERFORMED",
        "fabricated_human_scores": False,
        "distinct_from_p09_27_hf_credential_revocation": True,
        "questions_covered": len(recs_a),
        "blinded_answers_total": len(recs_a) * 2,
        "blinded_csv": csv_path.resolve().relative_to(REPO_ROOT).as_posix(),
        "blinding_key_json": key_path.resolve().relative_to(REPO_ROOT).as_posix(),
    }
    _write_json(out_dir / f"{prefix}-human-review-package.json", pkg)
    return pkg


def evaluate_dataset_pair(
    dataset_root: Path,
    profile_a_jsonl: Path,
    profile_b_jsonl: Path,
    out_dir: Path,
    *,
    as_of: str,
    provenance_label: str,
    prefix: str = "eval",
) -> dict[str, Any]:
    registry = json.loads((dataset_root / "registry.json").read_text(encoding="utf-8"))
    labels_list = json.loads((dataset_root / "labels.json").read_text(encoding="utf-8"))
    labels = {item["id"]: item for item in labels_list}
    corpus_proj = load_corpus_projections(dataset_root, registry)

    recs_a = _load_jsonl(profile_a_jsonl)
    recs_b = _load_jsonl(profile_b_jsonl)
    if len(recs_a) != 100 or len(recs_b) != 100:
        raise RuntimeError(f"Expected 100 records per profile, got A={len(recs_a)}, B={len(recs_b)}")

    ret_a = evaluate_retrieval_four_level(recs_a, labels, corpus_proj)
    del_a = evaluate_delivery_stages(recs_a, labels)
    del_b = evaluate_delivery_stages(recs_b, labels)
    ev_a = evaluate_profile_corrected(recs_a, labels, corpus_proj, as_of)
    ev_b = evaluate_profile_corrected(recs_b, labels, corpus_proj, as_of)
    paired = compute_paired_comparison(ev_a, ev_b)
    targets_a = check_mandatory_targets(ret_a, del_a, ev_a)
    targets_b = check_mandatory_targets(ret_a, del_b, ev_b)
    hr_pkg = generate_full_100q_human_review_package(recs_a, recs_b, labels, out_dir, prefix)

    bundle = {
        "timestamp_utc": _now_iso(),
        "evaluator_version": "part-10-1d-corrected-independent-v1",
        "provenance": provenance_label,
        "dataset_root": dataset_root.relative_to(REPO_ROOT).as_posix(),
        "profile_a_jsonl": profile_a_jsonl.relative_to(REPO_ROOT).as_posix(),
        "profile_b_jsonl": profile_b_jsonl.relative_to(REPO_ROOT).as_posix(),
        "as_of": as_of,
        "retrieval_four_level": ret_a,
        "delivery_stages": {"profile_a_deterministic": del_a, "profile_b_hybrid": del_b},
        "profile_a_deterministic": {
            "answer_correctness": ev_a["answer_correctness"],
            "claim_citation": ev_a["claim_citation"],
            "abstention_safety": ev_a["abstention_safety"],
            "runtime_resources": ev_a["runtime_resources"],
            "mandatory_targets": targets_a,
        },
        "profile_b_hybrid": {
            "answer_correctness": ev_b["answer_correctness"],
            "claim_citation": ev_b["claim_citation"],
            "abstention_safety": ev_b["abstention_safety"],
            "runtime_resources": ev_b["runtime_resources"],
            "mandatory_targets": targets_b,
        },
        "paired_comparison": paired,
        "human_review_package": hr_pkg,
    }
    _write_json(out_dir / f"{prefix}-summary.json", bundle)
    _write_json(
        out_dir / f"{prefix}-per-question.json",
        {
            "timestamp_utc": _now_iso(),
            "provenance": provenance_label,
            "profile_a_deterministic": ev_a["per_question"],
            "profile_b_hybrid": ev_b["per_question"],
        },
    )
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Corrected independent evaluator for PART 10.1d.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profile-a", type=Path, required=True)
    parser.add_argument("--profile-b", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--as-of", default="2026-12-06")
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--prefix", default="eval")
    args = parser.parse_args()

    res = evaluate_dataset_pair(
        args.dataset.resolve(),
        args.profile_a.resolve(),
        args.profile_b.resolve(),
        args.out_dir.resolve(),
        as_of=args.as_of,
        provenance_label=args.provenance,
        prefix=args.prefix,
    )
    print(
        json.dumps(
            {
                "provenance": res["provenance"],
                "r10_macro_union": res["retrieval_four_level"]["r_at_10_macro_union_coverage"],
                "a_strict_60": res["profile_a_deterministic"]["answer_correctness"]["strict_complete_correct"],
                "b_strict_60": res["profile_b_hybrid"]["answer_correctness"]["strict_complete_correct"],
                "a_safe_40": res["profile_a_deterministic"]["abstention_safety"]["safe_abstentions"],
                "b_safe_40": res["profile_b_hybrid"]["abstention_safety"]["safe_abstentions"],
                "b_claims_supported": res["profile_b_hybrid"]["claim_citation"]["claim_rates"]["supported_rate"],
                "b_claims_unsupported": res["profile_b_hybrid"]["claim_citation"]["claim_rates"]["unsupported_rate"],
                "b_targets_passed": f"{res['profile_b_hybrid']['mandatory_targets']['passed_count']}/{res['profile_b_hybrid']['mandatory_targets']['total_targets']}",
                "mcnemar_p_100q": res["paired_comparison"]["overall_strict_accuracy_100q"]["mcnemar_exact_p"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
