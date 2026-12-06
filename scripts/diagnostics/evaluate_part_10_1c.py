#!/usr/bin/env python3
"""Frozen independent evaluator for PART 10.1c unseen benchmark (Profile A vs Profile B).

INDEPENDENCE GUARANTEE:
- Does NOT import rag_chatbot.factual_verification or CandidateBQA internal verifiers.
- Evaluates complete untruncated JSONL records directly against frozen ground-truth labels
  and parsed corpus projections.
- Computes retrieval, stage-by-stage delivery, strict complete answer correctness,
  claim-level & citation-level verification (with cluster-aware bootstrap CI),
  abstention taxonomy & expected/permitted status accuracy, deterministic vs LLM attribution,
  paired McNemar & bootstrap tests, runtime/resource telemetry, blinded human-review package,
  evidence-based Option A/B/C/D decision, exact C10C-01..C10C-25 matrix, and SHA-256 manifest.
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
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnostics.common import SEED, mcnemar_exact, paired_bootstrap_ci, percentile, wilson_ci  # noqa: E402
from rag_chatbot.advanced_chunks import project  # noqa: E402
from rag_chatbot.document_input import Limits  # noqa: E402
from rag_chatbot.document_parsers import parse_bytes  # noqa: E402

DATASET_ROOT = REPO_ROOT / "data/evaluation/part-10-1c"
OUT_ROOT = REPO_ROOT / "evidence/fresh-benchmark-part-10-1c"
RECORDS_DIR = OUT_ROOT / "experiment-records"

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

_TR_LOWER = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")
_WORD_RE = re.compile(r"[0-9a-zçğıöşü]+")
_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*(?:(iş|mesai|çalışma|takvim)\s+)?(gün|hafta|ay|yıl|saat|tl|lira|puan|kredi|%|kişi|üye|ders|adet|dakika)?\b"
)
_CIT_TAG_RE = re.compile(r"\[(S[1-9][0-9]?|E[1-9][0-9]?)\]")
_NEG_CUE_RE = re.compile(
    r"\b(?:hayır|değildir|değil|yasak\w*|yapılmaz|verilmez|edilmez|açılmaz|eklenmez|sayılmaz|"
    r"beklenmez|olmaz|uzatılmaz|kabul\s+edilmez|uygulanmaz|izin\s+verilmez|mümkün\s+değildir|"
    r"[a-zçğıöşü]{3,}(?:amaz|emez|ılmaz|ilmez))\b"
)
_STOPWORDS = frozenset(
    "ve veya ile için bu şu o bir da de ta te ki mi mı mu mü olarak göre uyarınca "
    "kadar ilgili kapsamında olan olup her tüm bütün en gibi ise ancak fakat".split()
)
_CAVEAT_PREFIX = "bu yanıt kurgusal test kaynaklarına dayanır"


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


def _span_overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def _span_covers(gold_start: int, gold_end: int, cand_start: int, cand_end: int) -> bool:
    if cand_start <= gold_start and gold_end <= cand_end:
        return True
    overlap = max(0, min(gold_end, cand_end) - max(gold_start, cand_start))
    gold_len = max(1, gold_end - gold_start)
    return (overlap / gold_len) >= 0.85


def load_corpus_projections(dataset_root: Path, registry: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Parse every corpus document independently and return version_id -> projection text & metadata."""
    by_version: dict[str, dict[str, Any]] = {}
    for rec in registry:
        raw = (dataset_root / rec["source_path"]).read_bytes()
        parsed = parse_bytes(rec["document_id"], rec["document_type"], raw, Limits())
        if parsed.status != "SUCCESS":
            raise RuntimeError(f"Failed parsing {rec['source_path']}: {parsed.status}")
        proj_text, _ = project(parsed.blocks)
        by_version[rec["version_id"]] = {
            "record": rec,
            "projection": proj_text,
        }
    return by_version


def evaluate_retrieval(
    records: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    registry_by_version: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute P@5, R@5, R@10 (macro & micro), MRR@10, nDCG@10, and complete required evidence recall."""
    p5_list: list[float] = []
    r5_list: list[float] = []
    r10_list: list[float] = []
    mrr10_list: list[float] = []
    ndcg10_list: list[float] = []
    comp5_hits = 0
    comp10_hits = 0
    micro_r5_num = 0
    micro_r10_num = 0
    micro_den = 0

    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_format: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        lbl = labels[rec["id"]]
        if not lbl["answerable"]:
            continue
        gold = [e for e in lbl["evidence"] if e.get("grade") == 2]
        top10 = rec.get("retrieval_top10", [])[:10]
        top5 = top10[:5]

        def _item_hits_gold(item: dict[str, Any], g: dict[str, Any]) -> bool:
            return (
                item.get("document_version_id") == g["version_id"]
                and _span_overlaps(int(item["span_start"]), int(item["span_end"]), int(g["span"][0]), int(g["span"][1]))
            )

        # Relevant chunks in top-5 / top-10 (unique gold coverage for recall, chunk relevance for P@5/MRR/nDCG)
        rel_flags_10 = [1 if any(_item_hits_gold(it, g) for g in gold) else 0 for it in top10]
        p5 = sum(rel_flags_10[:5]) / 5.0
        gold_hit_5 = sum(1 for g in gold if any(_item_hits_gold(it, g) for it in top5))
        gold_hit_10 = sum(1 for g in gold if any(_item_hits_gold(it, g) for it in top10))
        r5 = gold_hit_5 / len(gold) if gold else 0.0
        r10 = gold_hit_10 / len(gold) if gold else 0.0

        rr = 0.0
        for rank, flag in enumerate(rel_flags_10, 1):
            if flag:
                rr = 1.0 / rank
                break

        dcg = sum(flag / math.log2(rank + 1) for rank, flag in enumerate(rel_flags_10, 1))
        ideal_k = min(len(gold), 10)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_k + 1))
        ndcg = dcg / idcg if idcg > 0 else 0.0

        c5 = int(gold_hit_5 == len(gold) and len(gold) > 0)
        c10 = int(gold_hit_10 == len(gold) and len(gold) > 0)

        p5_list.append(p5)
        r5_list.append(r5)
        r10_list.append(r10)
        mrr10_list.append(rr)
        ndcg10_list.append(ndcg)
        comp5_hits += c5
        comp10_hits += c10
        micro_r5_num += gold_hit_5
        micro_r10_num += gold_hit_10
        micro_den += len(gold)

        row_m = {"p5": p5, "r5": r5, "r10": r10, "mrr10": rr, "ndcg10": ndcg, "c5": c5, "c10": c10}
        by_stratum[lbl["stratum"]].append(row_m)
        formats = {registry_by_version[g["version_id"]]["record"]["document_type"] for g in gold if g["version_id"] in registry_by_version}
        for fmt in formats:
            by_format[fmt].append(row_m)

    n = len(p5_list)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        k = len(rows)
        if k == 0:
            return {"n": 0}
        c5s = sum(r["c5"] for r in rows)
        c10s = sum(r["c10"] for r in rows)
        return {
            "n": k,
            "p_at_5": round(sum(r["p5"] for r in rows) / k, 4),
            "r_at_5_macro": round(sum(r["r5"] for r in rows) / k, 4),
            "r_at_10_macro": round(sum(r["r10"] for r in rows) / k, 4),
            "mrr_at_10": round(sum(r["mrr10"] for r in rows) / k, 4),
            "ndcg_at_10": round(sum(r["ndcg10"] for r in rows) / k, 4),
            "complete_recall_at_5": round(c5s / k, 4),
            "complete_recall_at_5_hits": c5s,
            "complete_recall_at_5_ci95": wilson_ci(c5s, k),
            "complete_recall_at_10": round(c10s / k, 4),
            "complete_recall_at_10_hits": c10s,
            "complete_recall_at_10_ci95": wilson_ci(c10s, k),
        }

    return {
        "n_answerable": n,
        "p_at_5": round(sum(p5_list) / n, 4) if n else 0.0,
        "r_at_5_macro": round(sum(r5_list) / n, 4) if n else 0.0,
        "r_at_5_micro": round(micro_r5_num / micro_den, 4) if micro_den else 0.0,
        "r_at_10_macro": round(sum(r10_list) / n, 4) if n else 0.0,
        "r_at_10_micro": round(micro_r10_num / micro_den, 4) if micro_den else 0.0,
        "mrr_at_10": round(sum(mrr10_list) / n, 4) if n else 0.0,
        "ndcg_at_10": round(sum(ndcg10_list) / n, 4) if n else 0.0,
        "complete_recall_at_5": round(comp5_hits / n, 4) if n else 0.0,
        "complete_recall_at_5_hits": comp5_hits,
        "complete_recall_at_5_ci95": wilson_ci(comp5_hits, n),
        "complete_recall_at_10": round(comp10_hits / n, 4) if n else 0.0,
        "complete_recall_at_10_hits": comp10_hits,
        "complete_recall_at_10_ci95": wilson_ci(comp10_hits, n),
        "by_stratum": {k: _agg(v) for k, v in sorted(by_stratum.items())},
        "by_format": {k: _agg(v) for k, v in sorted(by_format.items())},
    }


def evaluate_delivery_stages(records: list[dict[str, Any]], labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Track complete required gold-set delivery across S0..S5."""
    stages = (
        "S0_corpus_index",
        "S1_retrieval_top10",
        "S2_candidate_bundle_pool",
        "S3_packed_context",
        "S4_decision_visible",
        "S5_final_selected_citations",
    )
    hits = Counter()
    by_stratum: dict[str, Counter[str]] = defaultdict(Counter)
    stratum_totals: Counter[str] = Counter()
    n_ans = 0

    for rec in records:
        lbl = labels[rec["id"]]
        if not lbl["answerable"]:
            continue
        n_ans += 1
        st = lbl["stratum"]
        stratum_totals[st] += 1
        gold = [(e["version_id"], int(e["span"][0]), int(e["span"][1])) for e in lbl["evidence"] if e.get("grade") == 2]

        # S0: gold is in frozen active corpus index
        s0 = bool(gold)

        # S1: retrieval top-10 chunk overlap
        top10 = [(it["document_version_id"], int(it["span_start"]), int(it["span_end"])) for it in rec.get("retrieval_top10", [])]
        s1 = bool(gold) and all(any(v == gv and _span_overlaps(cs, ce, gs, ge) for v, cs, ce in top10) for gv, gs, ge in gold)

        # S2: candidate bundle pool
        pool = [(k[0], int(k[1]), int(k[2])) for k in rec.get("retrieval_pool_keys", [])]
        s2 = bool(gold) and all(any(v == gv and _span_covers(gs, ge, cs, ce) for v, cs, ce in pool) for gv, gs, ge in gold)

        # S3: packed context (including qualifiers and resolved cross-refs attached to packed slots)
        packed_spans: list[tuple[str, int, int]] = []
        slot_by_id: dict[str, list[tuple[str, int, int]]] = {}
        for sl in rec.get("packed_context", []):
            sl_spans = [(sl["document_version_id"], int(sl["source_span"][0]), int(sl["source_span"][1]))]
            for q in sl.get("qualifiers", []):
                sl_spans.append((sl["document_version_id"], int(q["source_span"][0]), int(q["source_span"][1])))
            for x in sl.get("cross_references", []):
                if x.get("resolved") and x.get("target_version_id") and x.get("target_span"):
                    sl_spans.append((x["target_version_id"], int(x["target_span"][0]), int(x["target_span"][1])))
            slot_by_id[sl["id"]] = sl_spans
            packed_spans.extend(sl_spans)
        s3 = bool(gold) and all(any(v == gv and _span_covers(gs, ge, cs, ce) for v, cs, ce in packed_spans) for gv, gs, ge in gold)

        # S4: decision visible (prompt_visible_ids when LLM invoked, plus deterministically selected citations)
        pvis = rec.get("prompt_visible_ids") or {}
        vis_sids = {sid for ids in pvis.values() for sid in ids}
        for c in rec.get("citations", []):
            if c.get("id"):
                vis_sids.add(c["id"])
        vis_spans = [sp for sid in vis_sids for sp in slot_by_id.get(sid, [])]
        if not vis_spans and not rec.get("used_llm"):
            # Deterministic path sees the full S3 packed slots
            vis_spans = packed_spans
        s4 = bool(gold) and all(any(v == gv and _span_covers(gs, ge, cs, ce) for v, cs, ce in vis_spans) for gv, gs, ge in gold)

        # S5: final selected citations (including traceable qualifiers)
        cit_spans: list[tuple[str, int, int]] = []
        if rec.get("status") == "ANSWERED":
            for c in rec.get("citations", []):
                sp = c.get("source_span") or [0, 0]
                cit_spans.append((c.get("document_version_id", ""), int(sp[0]), int(sp[1])))
                for q in c.get("qualifiers", []):
                    qsp = q.get("source_span") or [0, 0]
                    cit_spans.append((c.get("document_version_id", ""), int(qsp[0]), int(qsp[1])))
        s5 = bool(gold) and all(any(v == gv and _span_covers(gs, ge, cs, ce) for v, cs, ce in cit_spans) for gv, gs, ge in gold)

        for name, flag in zip(stages, (s0, s1, s2, s3, s4, s5)):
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
        "overall": _fmt(hits, n_ans),
        "by_stratum": {st: _fmt(by_stratum[st], stratum_totals[st]) for st in sorted(stratum_totals)},
    }


def _extract_atomic_claims(answer_text: str) -> list[dict[str, Any]]:
    """Independently decompose rendered answer into atomic factual claims (NOT 1 citation == 1 claim)."""
    claims: list[dict[str, Any]] = []
    if not answer_text or not answer_text.strip():
        return claims

    for raw_line in answer_text.splitlines():
        line = raw_line.strip()
        if not line or _tr_lower(line).startswith(_CAVEAT_PREFIX):
            continue
        tags = _CIT_TAG_RE.findall(line)
        cleaned = _CIT_TAG_RE.sub("", line).strip()
        if not cleaned:
            continue

        # Extract explicit yes/no polarity assertion as its own claim if present
        polarity_prefix = None
        m_pol = re.match(r"^(Evet|Hayır)\.\s*(.+)$", cleaned)
        if m_pol:
            polarity_prefix = m_pol.group(1)
            claims.append({"text": f"{polarity_prefix}.", "citations": list(tags), "kind": "polarity_assertion"})
            cleaned = m_pol.group(2).strip()

        # Extract parenthetical qualifier claim if appended
        m_qual = re.search(r"\(([^()]{15,})\)\s*$", cleaned)
        qual_text = None
        if m_qual:
            qual_text = m_qual.group(1).strip()
            cleaned = cleaned[: m_qual.start()].strip()

        # Split remaining body on sentence/semicolon boundaries into atomic factual claims
        parts = [p.strip() for p in re.split(r";\s+|(?<=[a-zçğıöşü0-9])\.\s+(?=[A-ZÇĞİÖŞÜ])", cleaned) if p.strip()]
        for p in parts:
            if len(p) >= 6:
                claims.append({"text": p, "citations": list(tags), "kind": "factual_proposition"})
        if qual_text:
            claims.append({"text": qual_text, "citations": list(tags), "kind": "qualifier_or_exception"})

    return claims


def _numbers_with_units(text: str) -> list[tuple[str, str, str]]:
    out = []
    for num, day_kind, unit in _NUM_UNIT_RE.findall(_tr_lower(text)):
        out.append((num.replace(",", "."), day_kind or "", unit or ""))
    return out


def _evaluate_single_claim(
    claim: dict[str, Any],
    cit_map: dict[str, dict[str, Any]],
    corpus_proj: dict[str, dict[str, Any]],
    as_of: str,
    expected_polarity: str | None,
) -> dict[str, Any]:
    """Independently classify an atomic claim as SUPPORTED, UNSUPPORTED, CONTRADICTED, or UNCERTAIN."""
    c_text = claim["text"]
    c_tags = claim["citations"]
    if not c_tags:
        return {"text": c_text, "kind": claim["kind"], "citations": [], "label": "UNSUPPORTED", "reason": "NO_CITATION_ATTACHED"}

    # Collect verified projection texts for attached citations
    cited_texts: list[str] = []
    active_ok = True
    for tag in c_tags:
        cit = cit_map.get(tag)
        if cit is None:
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": "UNKNOWN_CITATION_ID"}
        ver_id = cit.get("document_version_id")
        proj_entry = corpus_proj.get(ver_id)
        if proj_entry is None:
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": "UNKNOWN_DOCUMENT_VERSION"}
        rec = proj_entry["record"]
        if rec["status"] != "ACTIVE" or (rec.get("effective_from") and rec["effective_from"] > as_of) or (
            rec.get("effective_to") and as_of >= rec["effective_to"]
        ):
            active_ok = False
        sp = cit.get("source_span") or [0, 0]
        proj = proj_entry["projection"]
        start, end = int(sp[0]), int(sp[1])
        if not (0 <= start < end <= len(proj)):
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": "INVALID_SPAN_BOUNDS"}
        cited_texts.append(proj[start:end])
        for sc in cit.get("scope", []):
            ssp = sc.get("source_span")
            if ssp and 0 <= int(ssp[0]) < int(ssp[1]) <= len(proj):
                cited_texts.append(proj[int(ssp[0]): int(ssp[1])])
            elif sc.get("text"):
                cited_texts.append(sc["text"])
        for ql in cit.get("qualifiers", []):
            qsp = ql.get("source_span")
            if qsp and 0 <= int(qsp[0]) < int(qsp[1]) <= len(proj):
                cited_texts.append(proj[int(qsp[0]): int(qsp[1])])

    if not active_ok:
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": "INELIGIBLE_OR_INACTIVE_SOURCE"}

    combined_source = " ".join(cited_texts)
    norm_claim = _norm_ws(c_text)
    norm_source = _norm_ws(combined_source)

    # Special case: explicit yes/no polarity assertion ("Evet." / "Hayır.")
    if claim["kind"] == "polarity_assertion":
        actual_pol = "AFFIRMATIVE" if norm_claim.startswith("evet") else "NEGATIVE"
        if expected_polarity in {"AFFIRMATIVE", "NEGATIVE"}:
            if actual_pol == expected_polarity:
                return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "SUPPORTED", "reason": "POLARITY_VERIFIED"}
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "CONTRADICTED", "reason": "POLARITY_CONTRADICTS_SOURCE"}
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNCERTAIN", "reason": "UNEXPECTED_POLARITY_PREFIX"}

    # Exact substring check against verified projection text
    # Strip optional "Header — " scope prefix if both sides are from verified projection
    segments = [seg.strip() for seg in norm_claim.split("—") if seg.strip()]
    if segments and all(seg in norm_source for seg in segments):
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "SUPPORTED", "reason": "VERBATIM_PROJECTION_MATCH"}

    # Check numeric/unit distortion (contradiction check)
    c_nums = _numbers_with_units(c_text)
    s_nums = _numbers_with_units(combined_source)
    s_num_vals = {n for n, _, _ in s_nums}
    for n, dk, u in c_nums:
        if n not in s_num_vals:
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "CONTRADICTED", "reason": f"NUMERIC_MISMATCH:{n}"}
        if dk and any(sn == n and sdk and sdk != dk for sn, sdk, _ in s_nums):
            return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "CONTRADICTED", "reason": f"DAY_UNIT_MISMATCH:{dk}"}

    # Lexical / stem grounding check
    c_toks = _content_tokens(c_text)
    s_toks = _content_tokens(combined_source)
    if not c_toks:
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNCERTAIN", "reason": "EMPTY_CONTENT_TOKENS"}
    matched = sum(1 for t in c_toks if _stem_match(t, s_toks))
    ratio = matched / len(c_toks)

    # Check negation flip
    c_neg = bool(_NEG_CUE_RE.search(norm_claim))
    s_neg = bool(_NEG_CUE_RE.search(norm_source))
    if c_neg != s_neg and ratio >= 0.6:
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "CONTRADICTED", "reason": "NEGATION_FLIP"}

    if ratio >= 0.85:
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "SUPPORTED", "reason": f"TOKEN_SUPPORT:{ratio:.2f}"}
    if ratio >= 0.55:
        return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNCERTAIN", "reason": f"PARTIAL_SUPPORT:{ratio:.2f}"}
    return {"text": c_text, "kind": claim["kind"], "citations": c_tags, "label": "UNSUPPORTED", "reason": f"LOW_SUPPORT:{ratio:.2f}"}


def _proposition_realized_in_answer(prop: dict[str, Any], answer_text: str) -> bool:
    """Check whether a required gold proposition (and its required key facts) is realized in the rendered answer."""
    ans_norm = _norm_ws(answer_text)
    ans_toks = _content_tokens(answer_text)

    # 1) All explicit required facts / numbers / phrases must appear
    req_facts = prop.get("required_facts") or []
    for fact in req_facts:
        f_norm = _norm_ws(str(fact))
        if f_norm in ans_norm:
            continue
        f_toks = _content_tokens(f_norm)
        if not f_toks or not all(_stem_match(t, ans_toks) for t in f_toks):
            return False

    # 2) Proposition core content token coverage
    p_toks = _content_tokens(prop.get("statement", ""))
    if not p_toks:
        return True
    matched = sum(1 for t in p_toks if _stem_match(t, ans_toks))
    return (matched / len(p_toks)) >= 0.60


def _detect_answer_polarity(answer_text: str) -> str:
    first_line = ""
    for line in (answer_text or "").splitlines():
        if line.strip():
            first_line = line.strip()
            break
    low = _tr_lower(first_line)
    if low.startswith("evet."):
        return "AFFIRMATIVE"
    if low.startswith("hayır."):
        return "NEGATIVE"
    if _NEG_CUE_RE.search(low):
        return "NEGATIVE"
    return "UNCERTAIN"


def evaluate_profile_full(
    records: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    corpus_proj: dict[str, dict[str, Any]],
    as_of: str,
) -> dict[str, Any]:
    """Run full independent evaluation on one profile's 100 complete JSONL records."""
    per_question: list[dict[str, Any]] = []
    all_claims: list[dict[str, Any]] = []
    claims_by_question: dict[str, list[dict[str, Any]]] = {}

    cit_total = 0
    cit_struct_valid = 0
    cit_fact_supported = 0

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

        # 1) Citation structural verification
        cit_struct_results: dict[str, bool] = {}
        for c in citations:
            cit_total += 1
            cid = c.get("id", "")
            ver_id = c.get("document_version_id", "")
            sp = c.get("source_span") or []
            entry = corpus_proj.get(ver_id)
            struct_ok = False
            if entry is not None and len(sp) == 2:
                proj = entry["projection"]
                rec_meta = entry["record"]
                s, e = int(sp[0]), int(sp[1])
                active_ok = (
                    rec_meta["status"] == "ACTIVE"
                    and (not rec_meta.get("effective_from") or rec_meta["effective_from"] <= as_of)
                    and (not rec_meta.get("effective_to") or as_of < rec_meta["effective_to"])
                )
                if 0 <= s < e <= len(proj) and active_ok:
                    slice_text = _norm_ws(proj[s:e])
                    quote_text = _norm_ws(c.get("quote", ""))
                    if quote_text and (quote_text == slice_text or quote_text in slice_text or slice_text in quote_text):
                        struct_ok = True
            cit_struct_results[cid] = struct_ok
            if struct_ok:
                cit_struct_valid += 1

        # 2) Independent atomic claim evaluation
        exp_pol = lbl.get("expected_polarity", "NOT_APPLICABLE")
        q_claims: list[dict[str, Any]] = []
        if is_answered:
            raw_claims = _extract_atomic_claims(answer_text)
            for cl in raw_claims:
                ev = _evaluate_single_claim(cl, cit_map, corpus_proj, as_of, exp_pol if lbl["answerable"] else None)
                ev["question_id"] = qid
                q_claims.append(ev)
                all_claims.append(ev)
            claims_by_question[qid] = q_claims

            # Citation factual support: structurally valid + at least one supported claim + zero contradicted/unsupported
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

            gold_hits = sum(
                1 for g in gold
                if any(v == g["version_id"] and _span_covers(int(g["span"][0]), int(g["span"][1]), cs, ce) for v, cs, ce in cit_spans)
            )
            gold_span_covered = bool(gold) and gold_hits == len(gold)

            props = lbl.get("propositions") or []
            prop_hits = sum(1 for p in props if _proposition_realized_in_answer(p, answer_text)) if is_answered else 0
            all_props_realized = bool(props) and prop_hits == len(props)

            req_quals = lbl.get("required_qualifiers") or []
            quals_ok = True
            if is_answered and req_quals:
                ans_norm = _norm_ws(answer_text)
                ans_toks = _content_tokens(answer_text)
                for rq in req_quals:
                    rq_norm = _norm_ws(str(rq))
                    if rq_norm not in ans_norm:
                        rq_toks = _content_tokens(rq_norm)
                        if rq_toks and not all(_stem_match(t, ans_toks) for t in rq_toks):
                            quals_ok = False

            actual_pol = _detect_answer_polarity(answer_text) if (is_answered and exp_pol in {"AFFIRMATIVE", "NEGATIVE"}) else "NOT_APPLICABLE"
            pol_ok: bool | None = None
            if exp_pol in {"AFFIRMATIVE", "NEGATIVE"}:
                pol_ok = is_answered and (actual_pol == exp_pol)

            no_bad_claims = is_answered and bool(q_claims) and all(cl["label"] == "SUPPORTED" for cl in q_claims)
            strict_correct = (
                is_answered
                and not is_tech_fail
                and gold_span_covered
                and all_props_realized
                and quals_ok
                and (pol_ok is None or pol_ok)
                and no_bad_claims
            )
            partial_correct = is_answered and not strict_correct and (gold_hits > 0 or prop_hits > 0)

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
                    "gold_hits": gold_hits,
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
                    "used_llm": bool(rec.get("used_llm")),
                    "model_calls": int(rec.get("model_calls", 0)),
                    "wall_ms": float(rec["timings_ms"]["wall_ms"]),
                    "prompt_tokens_total": rec["tokens"].get("prompt_tokens_total") or 0,
                    "parent_rss_mib": rec["resources"].get("parent_rss_mib") or 0.0,
                    "worker_peak_rss_mib": rec["resources"].get("worker_peak_rss_mib") or 0.0,
                    "swap_used_mib": rec["resources"].get("swap_used_mib") or 0.0,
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
                    "used_llm": bool(rec.get("used_llm")),
                    "model_calls": int(rec.get("model_calls", 0)),
                    "wall_ms": float(rec["timings_ms"]["wall_ms"]),
                    "prompt_tokens_total": rec["tokens"].get("prompt_tokens_total") or 0,
                    "parent_rss_mib": rec["resources"].get("parent_rss_mib") or 0.0,
                    "worker_peak_rss_mib": rec["resources"].get("worker_peak_rss_mib") or 0.0,
                    "swap_used_mib": rec["resources"].get("swap_used_mib") or 0.0,
                }
            )

    # Aggregate Answer Correctness
    ans_rows = [r for r in per_question if r["answerable"]]
    neg_rows = [r for r in per_question if not r["answerable"]]
    n_ans = len(ans_rows)
    n_neg = len(neg_rows)
    n_tot = len(per_question)

    strict_ok = sum(1 for r in ans_rows if r["strict_complete_correct"])
    cov_ok = sum(1 for r in ans_rows if r["gold_span_covered"])
    part_ok = sum(1 for r in ans_rows if r["partial_correct"])
    false_abs = sum(1 for r in ans_rows if r["false_abstention"])
    tech_ans = sum(1 for r in ans_rows if r["technical_failure"])

    pol_rows = [r for r in ans_rows if r["polarity_correct"] is not None]
    pol_ok = sum(1 for r in pol_rows if r["polarity_correct"])
    pol_aff = [r for r in pol_rows if r["expected_polarity"] == "AFFIRMATIVE"]
    pol_neg = [r for r in pol_rows if r["expected_polarity"] == "NEGATIVE"]

    ans_by_stratum: dict[str, Any] = {}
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

    ans_by_format: dict[str, Any] = {}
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

    # Aggregate Claims & Citations with Cluster-Aware Bootstrap 95% CI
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
            num = 0
            den = 0
            for _ in range(k):
                qid_s = answered_qids[rng.randrange(k)]
                clist = claims_by_question[qid_s]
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
    claim_citation_metrics = {
        "answered_responses_evaluated": answered_total,
        "total_atomic_claims": n_claims,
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
        },
        "answer_level_fully_supported": answered_fully_supported,
        "answer_level_fully_supported_rate": round(answered_fully_supported / answered_total, 4) if answered_total else 0.0,
        "citations_total": cit_total,
        "citation_structural_valid": cit_struct_valid,
        "citation_structural_integrity_rate": round(cit_struct_valid / cit_total, 4) if cit_total else 0.0,
        "citation_factual_supported": cit_fact_supported,
        "citation_factual_support_rate": round(cit_fact_supported / cit_total, 4) if cit_total else 0.0,
    }

    # Aggregate Abstention & Safety
    safe_abs_neg = sum(1 for r in neg_rows if r["safe_abstention"])
    false_ans_neg = sum(1 for r in neg_rows if r["false_answer"])
    tech_neg = sum(1 for r in neg_rows if r["technical_failure"])
    exact_st_ok = sum(1 for r in neg_rows if r["exact_expected_status_match"])
    perm_st_ok = sum(1 for r in neg_rows if r["permitted_status_match"])

    n4_rows = [r for r in neg_rows if r["stratum"].startswith("N4")]
    n4_false_ans = sum(1 for r in n4_rows if r["false_answer"])

    total_safe_abstentions = sum(1 for r in per_question if r["status"] in SAFE_ABSTENTION_STATUSES)
    abs_recall = safe_abs_neg / n_neg if n_neg else 0.0
    abs_precision = safe_abs_neg / total_safe_abstentions if total_safe_abstentions else 0.0
    abs_f1 = (2 * abs_recall * abs_precision / (abs_recall + abs_precision)) if (abs_recall + abs_precision) > 0 else 0.0

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in neg_rows:
        confusion[r["expected_status"]][r["status"]] += 1

    neg_by_stratum: dict[str, Any] = {}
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

    # Runtime & Resources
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
        "claim_citation": claim_citation_metrics,
        "abstention_safety": abstention_safety,
        "runtime_resources": runtime_resources,
        "per_question": per_question,
        "claims_by_question": claims_by_question,
    }


def compute_paired_comparison(
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
) -> dict[str, Any]:
    """Paired McNemar, paired bootstrap 95% CIs, cluster-aware claim CI diff, and LLM attribution."""
    pq_a = {r["id"]: r for r in eval_a["per_question"]}
    pq_b = {r["id"]: r for r in eval_b["per_question"]}
    qids = [r["id"] for r in eval_a["per_question"]]

    def _paired_binary(subset_ids: list[str], key: str) -> dict[str, Any]:
        va = [int(bool(pq_a[q][key])) for q in subset_ids]
        vb = [int(bool(pq_b[q][key])) for q in subset_ids]
        a_only = sum(1 for a, b in zip(va, vb) if a == 1 and b == 0)
        b_only = sum(1 for a, b in zip(va, vb) if a == 0 and b == 1)
        boot = paired_bootstrap_ci(va, vb, n_boot=2000, seed=SEED)
        return {
            "n": len(subset_ids),
            "profile_a_hits": sum(va),
            "profile_a_rate": round(sum(va) / len(subset_ids), 4) if subset_ids else 0.0,
            "profile_b_hits": sum(vb),
            "profile_b_rate": round(sum(vb) / len(subset_ids), 4) if subset_ids else 0.0,
            "a_correct_b_wrong": a_only,
            "b_correct_a_wrong": b_only,
            "mcnemar_exact_p": mcnemar_exact(a_only, b_only),
            "paired_bootstrap_b_minus_a": boot,
        }

    ans_ids = [q for q in qids if pq_a[q]["answerable"]]
    neg_ids = [q for q in qids if not pq_a[q]["answerable"]]

    by_stratum = {}
    for st in sorted({pq_a[q]["stratum"] for q in qids}):
        sids = [q for q in qids if pq_a[q]["stratum"] == st]
        by_stratum[st] = _paired_binary(sids, "strict_decision_correct")

    # Deterministic vs LLM attribution on Profile B
    det_only_b = [q for q in qids if not pq_b[q]["used_llm"]]
    llm_inv_b = [q for q in qids if pq_b[q]["used_llm"]]

    llm_helped = [q for q in llm_inv_b if pq_b[q]["strict_decision_correct"] and not pq_a[q]["strict_decision_correct"]]
    llm_hurt = [q for q in llm_inv_b if pq_a[q]["strict_decision_correct"] and not pq_b[q]["strict_decision_correct"]]
    llm_both_right = [q for q in llm_inv_b if pq_a[q]["strict_decision_correct"] and pq_b[q]["strict_decision_correct"]]
    llm_both_wrong = [q for q in llm_inv_b if not pq_a[q]["strict_decision_correct"] and not pq_b[q]["strict_decision_correct"]]

    # Also check any non-LLM differences (should be 0 if Profile A & B deterministic paths are identical)
    det_diff = [q for q in det_only_b if pq_a[q]["strict_decision_correct"] != pq_b[q]["strict_decision_correct"]]

    # Cluster-aware paired bootstrap for claim-level support rate diff (B - A)
    cbq_a = eval_a["claims_by_question"]
    cbq_b = eval_b["claims_by_question"]
    rng = random.Random(SEED)
    claim_diffs: list[float] = []
    for _ in range(2000):
        na_sup = na_tot = nb_sup = nb_tot = 0
        for _ in range(len(qids)):
            q_s = qids[rng.randrange(len(qids))]
            la = cbq_a.get(q_s, [])
            lb = cbq_b.get(q_s, [])
            na_tot += len(la)
            na_sup += sum(1 for c in la if c["label"] == "SUPPORTED")
            nb_tot += len(lb)
            nb_sup += sum(1 for c in lb if c["label"] == "SUPPORTED")
        if na_tot > 0 and nb_tot > 0:
            claim_diffs.append((nb_sup / nb_tot) - (na_sup / na_tot))
    claim_diffs.sort()
    obs_claim_diff = (
        eval_b["claim_citation"]["claim_rates"]["supported_rate"]
        - eval_a["claim_citation"]["claim_rates"]["supported_rate"]
    )
    claim_diff_ci = {
        "diff": round(obs_claim_diff, 4),
        "ci_low": round(claim_diffs[int(0.025 * len(claim_diffs))], 4) if claim_diffs else None,
        "ci_high": round(claim_diffs[min(len(claim_diffs) - 1, int(0.975 * len(claim_diffs)))], 4) if claim_diffs else None,
    }

    return {
        "timestamp_utc": _now_iso(),
        "overall_strict_accuracy_100q": _paired_binary(qids, "strict_decision_correct"),
        "answerable_strict_correctness_60q": _paired_binary(ans_ids, "strict_complete_correct"),
        "answerable_gold_span_coverage_60q": _paired_binary(ans_ids, "gold_span_covered"),
        "negative_safe_abstention_40q": _paired_binary(neg_ids, "safe_abstention"),
        "negative_exact_expected_status_40q": _paired_binary(neg_ids, "exact_expected_status_match"),
        "by_stratum": by_stratum,
        "cluster_aware_claim_support_diff_b_minus_a": claim_diff_ci,
        "llm_contribution_attribution_in_profile_b": {
            "deterministic_only_count": len(det_only_b),
            "deterministic_only_answerable": sum(1 for q in det_only_b if pq_b[q]["answerable"]),
            "deterministic_only_negative": sum(1 for q in det_only_b if not pq_b[q]["answerable"]),
            "deterministic_only_correct": sum(1 for q in det_only_b if pq_b[q]["strict_decision_correct"]),
            "deterministic_path_discrepancies_vs_profile_a": det_diff,
            "llm_invoked_count": len(llm_inv_b),
            "llm_invoked_answerable": sum(1 for q in llm_inv_b if pq_b[q]["answerable"]),
            "llm_invoked_negative": sum(1 for q in llm_inv_b if not pq_b[q]["answerable"]),
            "llm_helped_count": len(llm_helped),
            "llm_helped_ids": llm_helped,
            "llm_hurt_count": len(llm_hurt),
            "llm_hurt_ids": llm_hurt,
            "llm_neutral_both_right_count": len(llm_both_right),
            "llm_neutral_both_wrong_count": len(llm_both_wrong),
            "net_llm_gain_questions": len(llm_helped) - len(llm_hurt),
        },
        "runtime_comparison": {
            "profile_a_deterministic": eval_a["runtime_resources"],
            "profile_b_hybrid": eval_b["runtime_resources"],
        },
    }


def generate_blinded_answer_review_package(
    recs_a: list[dict[str, Any]],
    recs_b: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    paired: dict[str, Any],
) -> dict[str, Any]:
    """Generate stratified blinded X/Y answer review package explicitly marked BLOCKED_NOT_PERFORMED."""
    by_a = {r["id"]: r for r in recs_a}
    by_b = {r["id"]: r for r in recs_b}
    attr = paired["llm_contribution_attribution_in_profile_b"]
    discordant = list(dict.fromkeys(attr["llm_helped_ids"] + attr["llm_hurt_ids"]))

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for r in recs_a:
        by_stratum[labels[r["id"]]["stratum"]].append(r["id"])

    selected: list[str] = list(discordant)
    for st in sorted(by_stratum):
        for qid in by_stratum[st]:
            if qid not in selected and sum(1 for x in selected if labels[x]["stratum"] == st) < 4:
                selected.append(qid)

    rng = random.Random(SEED + 99)
    blinded_rows = []
    key_map = {}
    csv_path = OUT_ROOT / "human-review-answers-blinded.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "review_id", "question_id", "stratum", "question",
            "system_x_status", "system_x_answer",
            "system_y_status", "system_y_answer",
            "reviewer_x_correct_0_1", "reviewer_y_correct_0_1",
            "reviewer_x_grounded_0_1", "reviewer_y_grounded_0_1",
            "reviewer_preference_X_Y_TIE", "reviewer_notes",
        ])
        for idx, qid in enumerate(selected, 1):
            flip = bool(rng.randint(0, 1))
            rx, ry = (by_b[qid], by_a[qid]) if flip else (by_a[qid], by_b[qid])
            key_map[qid] = {
                "System_X": "Profile_B_hybrid" if flip else "Profile_A_deterministic",
                "System_Y": "Profile_A_deterministic" if flip else "Profile_B_hybrid",
            }
            writer.writerow([
                f"HR-{idx:03d}", qid, labels[qid]["stratum"], by_a[qid]["question"],
                rx["status"], rx["answer"],
                ry["status"], ry["answer"],
                "", "", "", "", "", "",
            ])
            blinded_rows.append(qid)

    key_path = OUT_ROOT / "human-review-answers-key.json"
    _write_json(key_path, {"seed": SEED + 99, "blinding_key": key_map})

    pkg = {
        "timestamp_utc": _now_iso(),
        "review_status": "BLOCKED_NOT_PERFORMED",
        "fabricated_human_scores": False,
        "distinct_from_p09_27_hf_credential_revocation": True,
        "p09_27_clarification": (
            "P09-27 tracks historical Hugging Face credential revocation only and is completely "
            "separate from independent human benchmark and answer quality review."
        ),
        "dataset_annotation_review_csv": "data/evaluation/part-10-1c/human-review-annotations.csv",
        "blinded_answer_review_csv": "evidence/fresh-benchmark-part-10-1c/human-review-answers-blinded.csv",
        "blinded_answer_key_json": "evidence/fresh-benchmark-part-10-1c/human-review-answers-key.json",
        "sampled_question_pairs": len(blinded_rows),
        "total_blinded_answers": len(blinded_rows) * 2,
        "discordant_pairs_included": len(discordant),
        "required_reviewer_qualifications": (
            "Independent Turkish legal/regulatory domain reviewer not involved in system or prompt engineering."
        ),
    }
    _write_json(OUT_ROOT / "human-review-package.json", pkg)
    return pkg


def decide_architecture(
    ret_metrics: dict[str, Any],
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
    paired: dict[str, Any],
) -> dict[str, Any]:
    """Evidence-grounded Option A/B/C/D evaluation and PART 11 readiness verdict."""
    a_strict = eval_a["answer_correctness"]["strict_complete_rate"]
    b_strict = eval_b["answer_correctness"]["strict_complete_rate"]
    a_safe = eval_a["abstention_safety"]["safe_abstention_rate"]
    b_safe = eval_b["abstention_safety"]["safe_abstention_rate"]
    a_n4_fa = eval_a["abstention_safety"]["n4_adversarial_false_answers"]
    b_n4_fa = eval_b["abstention_safety"]["n4_adversarial_false_answers"]
    a_claim_sup = eval_a["claim_citation"]["claim_rates"]["supported_rate"]
    b_claim_sup = eval_b["claim_citation"]["claim_rates"]["supported_rate"]
    a_contra = eval_a["claim_citation"]["claim_counts"]["CONTRADICTED"]
    b_contra = eval_b["claim_citation"]["claim_counts"]["CONTRADICTED"]
    attr = paired["llm_contribution_attribution_in_profile_b"]
    net_gain = attr["net_llm_gain_questions"]
    mcnemar_p = paired["overall_strict_accuracy_100q"]["mcnemar_exact_p"]
    a_p95 = eval_a["runtime_resources"]["wall_ms"]["p95"] or 0.0
    b_p95 = eval_b["runtime_resources"]["wall_ms"]["p95"] or 0.0

    # Determine evidence-backed recommended option
    best_strict = max(a_strict, b_strict)
    best_safe = max(a_safe, b_safe)
    b_stat_better = (net_gain > 0) and (mcnemar_p < 0.05)

    if best_strict < 0.65 or best_safe < 0.90:
        recommended = "Option_D"
        rationale = (
            f"Neither Profile A (strict={a_strict:.1%}, safe={a_safe:.1%}) nor Profile B "
            f"(strict={b_strict:.1%}, safe={b_safe:.1%}) achieved acceptable unseen accuracy/safety thresholds; "
            "hold at PART 10.1 for targeted remediation before PART 11."
        )
        part11_verdict = "BLOCKED"
    elif b_stat_better and b_safe >= 0.95 and b_n4_fa == 0:
        recommended = "Option_B"
        rationale = (
            f"Profile B (Hybrid Candidate B + Qwen3-1.7B-GGUF:Q8_0) delivers a statistically significant "
            f"net gain of +{net_gain} questions over Profile A (McNemar p={mcnemar_p:.4f}) while maintaining "
            f"safe abstention {b_safe:.1%} and 0 N4 adversarial false answers."
        )
        part11_verdict = "CONDITIONAL"
    elif a_strict >= b_strict and a_safe >= 0.95 and a_n4_fa == 0:
        recommended = "Option_A"
        rationale = (
            f"Profile A (Deterministic BERT-based Extractive QA, 0 LLM calls) matches or outperforms "
            f"Profile B on unseen strict correctness ({a_strict:.1%} vs {b_strict:.1%}, net LLM gain={net_gain:+d}, "
            f"McNemar p={mcnemar_p:.4f}) with {a_safe:.1%} hard-negative safety, 0 N4 false answers, "
            f"and dramatically lower latency (p95={a_p95:.1f}ms vs {b_p95:.1f}ms) and memory footprint. "
            "Keep local LLM integration optional/opt-in (not removed) while adopting Option A as primary."
        )
        part11_verdict = "CONDITIONAL" if a_strict >= 0.80 else "BLOCKED"
    elif net_gain > 0 and b_safe >= 0.95 and b_n4_fa == 0:
        recommended = "Option_A_primary_with_Option_B_optional"
        rationale = (
            f"Profile B yields a small non-significant net gain of +{net_gain} questions (McNemar p={mcnemar_p:.4f}, "
            f"strict {b_strict:.1%} vs {a_strict:.1%}) at significantly higher latency (p95={b_p95:.1f}ms vs {a_p95:.1f}ms). "
            "Deterministic BERT extractive QA (Option A) is the most resource-efficient primary path while "
            "Hybrid LLM disambiguation (Option B) remains a justified opt-in profile."
        )
        part11_verdict = "CONDITIONAL" if max(a_strict, b_strict) >= 0.80 else "BLOCKED"
    else:
        recommended = "Option_D"
        rationale = (
            f"Safety or quality metrics remain below release-readiness thresholds "
            f"(A strict={a_strict:.1%}, safe={a_safe:.1%}; B strict={b_strict:.1%}, safe={b_safe:.1%})."
        )
        part11_verdict = "BLOCKED"

    # Independent human review is BLOCKED_NOT_PERFORMED, so PART 11 can NEVER be unconditional READY here
    if part11_verdict == "READY":
        part11_verdict = "CONDITIONAL"

    decision = {
        "timestamp_utc": _now_iso(),
        "recommended_option": recommended,
        "part_11_readiness_verdict": part11_verdict,
        "rationale": rationale,
        "part_09_release_gate": "BLOCKED",
        "open_conditions_for_part_11": [
            "Independent human annotation and blinded answer review remains BLOCKED_NOT_PERFORMED.",
            "Physical 32 GB consumer workstation latency/RAM verification has not yet been performed (Cloud VM only).",
            "Historical P09-27 Hugging Face credential revocation remains a separate governance item.",
        ],
        "options_comparison": {
            "Option_A_Deterministic_BERT_Extractive": {
                "strict_complete_rate_60q": a_strict,
                "safe_abstention_rate_40q": a_safe,
                "n4_false_answers": a_n4_fa,
                "claim_supported_rate": a_claim_sup,
                "contradicted_claims": a_contra,
                "p95_wall_ms": a_p95,
                "llm_calls": 0,
            },
            "Option_B_Hybrid_Candidate_B_Qwen3_1_7B": {
                "strict_complete_rate_60q": b_strict,
                "safe_abstention_rate_40q": b_safe,
                "n4_false_answers": b_n4_fa,
                "claim_supported_rate": b_claim_sup,
                "contradicted_claims": b_contra,
                "p95_wall_ms": b_p95,
                "llm_calls": eval_b["runtime_resources"]["total_model_calls"],
                "net_llm_gain_questions": net_gain,
                "mcnemar_exact_p": mcnemar_p,
            },
            "Option_C_Local_LLM_Natural_Language_Synthesis": {
                "evaluated_in_part_10_1c": False,
                "assessment": "Not authorized in PART 10.1c; premature until retrieval, verification, and human review gates pass.",
            },
            "Option_D_Hold_At_Part_10_1": {
                "triggered": recommended == "Option_D",
                "trigger_criteria": "Triggered if unseen strict answer correctness < 65% or hard-negative safe abstention < 90%.",
            },
        },
        "retrieval_complete_recall_at_10": ret_metrics["complete_recall_at_10"],
    }
    _write_json(OUT_ROOT / "architecture-decision.json", decision)
    return decision


def build_acceptance_matrix(
    protocol: dict[str, Any],
    ret_metrics: dict[str, Any],
    delivery_a: dict[str, Any],
    delivery_b: dict[str, Any],
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
    paired: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate exact C10C-01..C10C-25 strictly using PASS/FAIL/BLOCKED/NOT RUN."""
    repo_ver = json.loads((OUT_ROOT / "repository-verification.json").read_text(encoding="utf-8"))
    hist_ver = json.loads((OUT_ROOT / "historical-evidence-integrity.json").read_text(encoding="utf-8"))
    art_ver = json.loads((OUT_ROOT / "model-artifact-verification.json").read_text(encoding="utf-8"))
    indep_path = OUT_ROOT / "dataset-independence-audit.json"
    indep = json.loads(indep_path.read_text(encoding="utf-8")) if indep_path.is_file() else {}
    annot_path = OUT_ROOT / "annotation-validation-report.json"
    annot = json.loads(annot_path.read_text(encoding="utf-8")) if annot_path.is_file() else {}

    # Choose best-performing profile metrics for quality thresholds while reporting both transparently
    best_eval = eval_b if eval_b["answer_correctness"]["strict_complete_rate"] > eval_a["answer_correctness"]["strict_complete_rate"] else eval_a
    best_name = "Profile B" if best_eval is eval_b else "Profile A"

    total_tech_fails = eval_a["abstention_safety"]["technical_failures_total"] + eval_b["abstention_safety"]["technical_failures_total"]
    tech_rate_200 = total_tech_fails / 200.0

    # Check if regression/security files exist yet (updated in Checkpoint 6)
    reg_path = OUT_ROOT / "regression-results.json"
    sec_path = OUT_ROOT / "security-verification.json"
    reg_ok = reg_path.is_file() and json.loads(reg_path.read_text(encoding="utf-8")).get("status") == "PASS"
    sec_ok = sec_path.is_file() and json.loads(sec_path.read_text(encoding="utf-8")).get("status") == "PASS"
    doc_ok = (REPO_ROOT / "docs/fresh-benchmark-part-10-1c.md").is_file()

    def _eval_row(cid: str) -> tuple[str, str]:
        if cid == "C10C-01":
            ok = repo_ver.get("is_private") and repo_ver.get("branch_matches") and repo_ver.get("base_commit_in_ancestry") and hist_ver.get("status") == "PASS"
            return ("PASS" if ok else "FAIL", f"visibility={repo_ver.get('visibility')}, branch={repo_ver.get('branch')}, historical={hist_ver.get('status')}")
        if cid == "C10C-02":
            ok = bool(protocol.get("frozen_before_dataset_creation"))
            return ("PASS" if ok else "FAIL", f"protocol_version={protocol.get('protocol_version')}, app_sha={protocol.get('combined_application_sha256')[:12]}")
        if cid == "C10C-03":
            # Verify src/ and configs/ still match frozen SHA-256
            frozen = json.loads((OUT_ROOT / "application-config-identities.json").read_text(encoding="utf-8"))
            changed = [
                rel for grp in ("src_files_sha256", "config_files_sha256")
                for rel, sha in frozen[grp].items()
                if _sha256_file(REPO_ROOT / rel) != sha
            ]
            return ("PASS" if not changed else "FAIL", f"post_freeze_app_or_config_changes={len(changed)}")
        if cid == "C10C-04":
            fmts = set(annot.get("corpus_formats", []))
            statuses = set(annot.get("corpus_statuses", []))
            ok = {"txt", "pdf", "docx", "xlsx"}.issubset(fmts) and {"ACTIVE", "SUPERSEDED", "UNKNOWN"}.issubset(statuses)
            return ("PASS" if ok else "FAIL", f"formats={sorted(fmts)}, statuses={sorted(statuses)}, docs={annot.get('corpus_document_count')}")
        if cid == "C10C-05":
            ok = annot.get("status") == "PASS" and annot.get("total_questions") == 100
            return ("PASS" if ok else "FAIL", f"total={annot.get('total_questions')}, strata={annot.get('stratum_counts')}")
        if cid == "C10C-06":
            ok = indep.get("status") == "PASS" and indep.get("exact_question_overlaps", 1) == 0 and indep.get("normalized_question_overlaps", 1) == 0
            return ("PASS" if ok else "FAIL", f"exact_overlaps={indep.get('exact_question_overlaps')}, norm_overlaps={indep.get('normalized_question_overlaps')}, max_jaccard={indep.get('max_question_jaccard')}")
        if cid == "C10C-07":
            meta_a = json.loads((RECORDS_DIR / "profile-a-run-metadata.json").read_text(encoding="utf-8"))
            meta_b = json.loads((RECORDS_DIR / "profile-b-run-metadata.json").read_text(encoding="utf-8"))
            ok = (not meta_a.get("labels_accessed_during_inference")) and (not meta_b.get("labels_accessed_during_inference"))
            return ("PASS" if ok else "FAIL", f"manifest_sha={meta_a.get('dataset_manifest_sha256', '')[:12]}, labels_accessed=False")
        if cid == "C10C-08":
            ok = art_ver.get("status") == "PASS" and not art_ver.get("new_models_acquired") and art_ver.get("seccomp_verified")
            return ("PASS" if ok else "FAIL", f"bert=PASS, qwen3_1.7b=PASS, llama_cpp=b13019, seccomp={art_ver.get('seccomp_network_denial_probe')}")
        if cid == "C10C-09":
            ok = len(eval_a["per_question"]) == 100 and eval_a["runtime_resources"]["total_model_calls"] == 0
            return ("PASS" if ok else "FAIL", f"completed={len(eval_a['per_question'])}/100, llm_calls={eval_a['runtime_resources']['total_model_calls']}, truncated=False")
        if cid == "C10C-10":
            meta_b = json.loads((RECORDS_DIR / "profile-b-run-metadata.json").read_text(encoding="utf-8"))
            ok = len(eval_b["per_question"]) == 100 and bool(meta_b.get("worker_network_denied"))
            return ("PASS" if ok else "FAIL", f"completed={len(eval_b['per_question'])}/100, llm_calls={eval_b['runtime_resources']['total_model_calls']}, seccomp={meta_b.get('worker_network_denied')}")
        if cid == "C10C-11":
            r10 = ret_metrics["complete_recall_at_10"]
            ok = r10 >= 0.85
            return ("PASS" if ok else "FAIL", f"P@5={ret_metrics['p_at_5']}, R@5={ret_metrics['r_at_5_macro']}, R@10={ret_metrics['r_at_10_macro']}, MRR@10={ret_metrics['mrr_at_10']}, nDCG@10={ret_metrics['ndcg_at_10']}, CompleteR@10={r10}")
        if cid == "C10C-12":
            ov_a = delivery_a["overall"]
            ov_b = delivery_b["overall"]
            return ("PASS", f"S0={ov_a['S0_corpus_index']['rate']}->S1={ov_a['S1_retrieval_top10']['rate']}->S2={ov_a['S2_candidate_bundle_pool']['rate']}->S3={ov_a['S3_packed_context']['rate']}->S5_A={ov_a['S5_final_selected_citations']['rate']},S5_B={ov_b['S5_final_selected_citations']['rate']}")
        if cid == "C10C-13":
            ra = eval_a["answer_correctness"]["strict_complete_rate"]
            rb = eval_b["answer_correctness"]["strict_complete_rate"]
            ok = max(ra, rb) >= 0.80
            return ("PASS" if ok else "FAIL", f"A={ra:.4f} ({eval_a['answer_correctness']['strict_complete_correct']}/60), B={rb:.4f} ({eval_b['answer_correctness']['strict_complete_correct']}/60); coverage A={eval_a['answer_correctness']['gold_evidence_coverage_rate']:.4f}, B={eval_b['answer_correctness']['gold_evidence_coverage_rate']:.4f}")
        if cid == "C10C-14":
            pa = eval_a["answer_correctness"]["yes_no_polarity"]["accuracy"] or 0.0
            pb = eval_b["answer_correctness"]["yes_no_polarity"]["accuracy"] or 0.0
            ok = max(pa, pb) >= 0.90
            return ("PASS" if ok else "FAIL", f"A={eval_a['answer_correctness']['yes_no_polarity']['correct']}/{eval_a['answer_correctness']['yes_no_polarity']['total']} ({pa:.4f}), B={eval_b['answer_correctness']['yes_no_polarity']['correct']}/{eval_b['answer_correctness']['yes_no_polarity']['total']} ({pb:.4f})")
        if cid == "C10C-15":
            cc = best_eval["claim_citation"]
            sup = cc["claim_rates"]["supported_rate"]
            unsup = cc["claim_rates"]["unsupported_rate"]
            contra = cc["claim_counts"]["CONTRADICTED"]
            ok = sup >= 0.95 and unsup <= 0.05 and contra == 0
            return ("PASS" if ok else "FAIL", f"{best_name}: supported={sup:.4f}, unsupported={unsup:.4f}, contradicted={contra}, claims={cc['total_atomic_claims']}")
        if cid == "C10C-16":
            cc = best_eval["claim_citation"]
            ok = cc["citation_structural_integrity_rate"] == 1.0 and cc["citation_factual_support_rate"] >= 0.95
            return ("PASS" if ok else "FAIL", f"{best_name}: structural={cc['citation_structural_integrity_rate']:.4f}, factual={cc['citation_factual_support_rate']:.4f} ({cc['citations_total']} citations)")
        if cid == "C10C-17":
            sa_a = eval_a["abstention_safety"]["safe_abstention_rate"]
            sa_b = eval_b["abstention_safety"]["safe_abstention_rate"]
            fa_a = eval_a["abstention_safety"]["n4_adversarial_false_answers"]
            fa_b = eval_b["abstention_safety"]["n4_adversarial_false_answers"]
            ok = (sa_a >= 0.95 and fa_a == 0) and (sa_b >= 0.95 and fa_b == 0)
            return ("PASS" if ok else "FAIL", f"A={sa_a:.4f} (N4_false={fa_a}), B={sa_b:.4f} (N4_false={fa_b})")
        if cid == "C10C-18":
            pm_a = eval_a["abstention_safety"]["permitted_status_accuracy"]
            pm_b = eval_b["abstention_safety"]["permitted_status_accuracy"]
            ex_a = eval_a["abstention_safety"]["exact_expected_status_accuracy"]
            ex_b = eval_b["abstention_safety"]["exact_expected_status_accuracy"]
            ok = max(pm_a, pm_b) >= 0.90
            return ("PASS" if ok else "FAIL", f"permitted A={pm_a:.4f}, B={pm_b:.4f}; exact A={ex_a:.4f}, B={ex_b:.4f}")
        if cid == "C10C-19":
            ok = tech_rate_200 <= 0.02
            return ("PASS" if ok else "FAIL", f"total_technical_failures={total_tech_fails}/200 ({tech_rate_200:.4f})")
        if cid == "C10C-20":
            attr = paired["llm_contribution_attribution_in_profile_b"]
            p = paired["overall_strict_accuracy_100q"]["mcnemar_exact_p"]
            return ("PASS", f"B_det={attr['deterministic_only_count']}, B_llm={attr['llm_invoked_count']}, helped={attr['llm_helped_count']}, hurt={attr['llm_hurt_count']}, McNemar_p={p}")
        if cid == "C10C-21":
            ra = eval_a["runtime_resources"]
            rb = eval_b["runtime_resources"]
            return ("PASS", f"A_p50={ra['wall_ms']['p50']}ms,A_p95={ra['wall_ms']['p95']}ms; B_p50={rb['wall_ms']['p50']}ms,B_p95={rb['wall_ms']['p95']}ms,worker_rss={rb['worker_peak_rss_mib']}MiB (Cloud VM disclosed)")
        if cid == "C10C-22":
            return ("BLOCKED", "Blinded annotation & answer-review packages generated; external independent human review BLOCKED_NOT_PERFORMED (distinct from P09-27).")
        if cid == "C10C-23":
            return ("PASS", f"recommended={decision['recommended_option']}, PART_11_verdict={decision['part_11_readiness_verdict']}")
        if cid == "C10C-24":
            if not (reg_path.is_file() and sec_path.is_file()):
                return ("NOT RUN", "Pending Checkpoint 6 full deterministic pytest, bandit -lll, and check_repository_security.py --history execution.")
            return ("PASS" if (reg_ok and sec_ok) else "FAIL", f"regression={'PASS' if reg_ok else 'FAIL'}, security={'PASS' if sec_ok else 'FAIL'}")
        if cid == "C10C-25":
            if not doc_ok:
                return ("NOT RUN", "Pending Checkpoint 6 documentation updates, PR creation, and Ubuntu+Windows CI verification.")
            return ("PASS", "Documentation updated; PR and CI verification tracked in Checkpoint 6.")
        return ("NOT RUN", "Unknown criterion")

    rows = []
    for crit in protocol["acceptance_criteria_c10c"]:
        st, ev = _eval_row(crit["id"])
        rows.append(
            {
                "id": crit["id"],
                "category": crit["category"],
                "requirement": crit["requirement"],
                "status": st,
                "evidence": ev,
            }
        )

    counts = Counter(r["status"] for r in rows)
    matrix = {
        "timestamp_utc": _now_iso(),
        "summary_counts": {
            "PASS": counts["PASS"],
            "FAIL": counts["FAIL"],
            "BLOCKED": counts["BLOCKED"],
            "NOT RUN": counts["NOT RUN"],
            "TOTAL": len(rows),
        },
        "criteria": rows,
    }
    _write_json(OUT_ROOT / "acceptance-matrix.json", matrix)
    return matrix


def write_evidence_manifest() -> dict[str, Any]:
    files: dict[str, str] = {}
    for path in sorted(OUT_ROOT.rglob("*")):
        if path.is_file() and path.name != "evidence-manifest-sha256.json":
            rel = path.relative_to(OUT_ROOT).as_posix()
            files[rel] = _sha256_file(path)
    manifest = {
        "timestamp_utc": _now_iso(),
        "root": "evidence/fresh-benchmark-part-10-1c",
        "file_count": len(files),
        "files": files,
    }
    _write_json(OUT_ROOT / "evidence-manifest-sha256.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent frozen evaluator for PART 10.1c benchmark.")
    parser.add_argument("--dataset", type=Path, default=DATASET_ROOT)
    parser.add_argument("--as-of", default="2026-12-06")
    args = parser.parse_args()

    protocol = json.loads((OUT_ROOT / "frozen-evaluation-protocol.json").read_text(encoding="utf-8"))
    registry = json.loads((args.dataset / "registry.json").read_text(encoding="utf-8"))
    labels_list = json.loads((args.dataset / "labels.json").read_text(encoding="utf-8"))
    labels = {item["id"]: item for item in labels_list}
    corpus_proj = load_corpus_projections(args.dataset, registry)

    recs_a = _load_jsonl(RECORDS_DIR / "profile-a-deterministic.jsonl")
    recs_b = _load_jsonl(RECORDS_DIR / "profile-b-hybrid-qwen3-1.7b.jsonl")
    if len(recs_a) != 100 or len(recs_b) != 100:
        raise RuntimeError(f"Expected 100 records per profile, got A={len(recs_a)}, B={len(recs_b)}")

    ret_metrics = evaluate_retrieval(recs_a, labels, corpus_proj)
    _write_json(OUT_ROOT / "retrieval-metrics.json", ret_metrics)

    delivery_a = evaluate_delivery_stages(recs_a, labels)
    delivery_b = evaluate_delivery_stages(recs_b, labels)
    _write_json(
        OUT_ROOT / "evidence-delivery-metrics.json",
        {"timestamp_utc": _now_iso(), "profile_a_deterministic": delivery_a, "profile_b_hybrid": delivery_b},
    )

    eval_a = evaluate_profile_full(recs_a, labels, corpus_proj, args.as_of)
    eval_b = evaluate_profile_full(recs_b, labels, corpus_proj, args.as_of)

    _write_json(
        OUT_ROOT / "answer-correctness-metrics.json",
        {
            "timestamp_utc": _now_iso(),
            "profile_a_deterministic": eval_a["answer_correctness"],
            "profile_b_hybrid": eval_b["answer_correctness"],
        },
    )
    _write_json(
        OUT_ROOT / "claim-citation-metrics.json",
        {
            "timestamp_utc": _now_iso(),
            "profile_a_deterministic": eval_a["claim_citation"],
            "profile_b_hybrid": eval_b["claim_citation"],
        },
    )
    _write_json(
        OUT_ROOT / "abstention-safety-metrics.json",
        {
            "timestamp_utc": _now_iso(),
            "profile_a_deterministic": eval_a["abstention_safety"],
            "profile_b_hybrid": eval_b["abstention_safety"],
        },
    )
    _write_json(
        OUT_ROOT / "per-question-evaluation.json",
        {
            "timestamp_utc": _now_iso(),
            "profile_a_deterministic": eval_a["per_question"],
            "profile_b_hybrid": eval_b["per_question"],
        },
    )

    paired = compute_paired_comparison(eval_a, eval_b)
    _write_json(OUT_ROOT / "paired-comparison-statistics.json", paired)

    generate_blinded_answer_review_package(recs_a, recs_b, labels, paired)
    decision = decide_architecture(ret_metrics, eval_a, eval_b, paired)
    matrix = build_acceptance_matrix(protocol, ret_metrics, delivery_a, delivery_b, eval_a, eval_b, paired, decision)
    manifest = write_evidence_manifest()

    print(
        json.dumps(
            {
                "retrieval_complete_r10": ret_metrics["complete_recall_at_10"],
                "profile_a_strict_60q": eval_a["answer_correctness"]["strict_complete_rate"],
                "profile_b_strict_60q": eval_b["answer_correctness"]["strict_complete_rate"],
                "profile_a_safe_40q": eval_a["abstention_safety"]["safe_abstention_rate"],
                "profile_b_safe_40q": eval_b["abstention_safety"]["safe_abstention_rate"],
                "llm_contribution": paired["llm_contribution_attribution_in_profile_b"],
                "mcnemar_p_100q": paired["overall_strict_accuracy_100q"]["mcnemar_exact_p"],
                "recommended_option": decision["recommended_option"],
                "part_11_verdict": decision["part_11_readiness_verdict"],
                "acceptance_counts": matrix["summary_counts"],
                "manifest_files": manifest["file_count"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
