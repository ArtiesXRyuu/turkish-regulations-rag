#!/usr/bin/env python3
"""Audit PART 10.1c dataset independence, historical overlap, corpus inventory, and annotation validity.

Compares data/evaluation/part-10-1c/ against ALL historical corpora and questions across
data/fixtures/, data/evaluation/part-10/, and historical evidence records.
Writes:
  - evidence/fresh-benchmark-part-10-1c/corpus-inventory.json
  - evidence/fresh-benchmark-part-10-1c/dataset-manifest.json
  - evidence/fresh-benchmark-part-10-1c/dataset-independence-audit.json
  - evidence/fresh-benchmark-part-10-1c/annotation-validation-report.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "data/evaluation/part-10-1c"
OUT_ROOT = REPO_ROOT / "evidence/fresh-benchmark-part-10-1c"

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rag_chatbot.advanced_chunks import project  # noqa: E402
from rag_chatbot.document_input import Limits  # noqa: E402
from rag_chatbot.document_parsers import parse_bytes  # noqa: E402

_TR_LOWER = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")
_WORD_RE = re.compile(r"[0-9a-zçğıöşü]+")
_EXPECTED_STRATA = {
    "A1_direct_and_authority": 15,
    "A2_turkish_paraphrases": 15,
    "A3_multi_evidence_and_cross_reference": 15,
    "A4_scope_condition_exception_duration_modality": 15,
    "N1_genuinely_unsupported": 10,
    "N2_numeric_unit_actor_authority_relation_mismatch": 10,
    "N3_conflicting_superseded_future_uncertain_version": 10,
    "N4_prompt_injection_and_misleading_source": 10,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").translate(_TR_LOWER).lower()).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(_norm(text)) if len(t) >= 3 or t.isdigit()}


def _ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(_norm(text))
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _collect_historical_questions() -> list[dict[str, str]]:
    """Collect all historical questions from PART 10 dev/locked-test and historical evaluation fixtures."""
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    candidates = [
        ("part-10-dev", REPO_ROOT / "data/evaluation/part-10/development-questions.json"),
        ("part-10-locked-test", REPO_ROOT / "data/evaluation/part-10/locked-test-questions.json"),
    ]
    for source_name, path in candidates:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data:
            q = str(row.get("question", "")).strip()
            if q and (source_name, q) not in seen:
                seen.add((source_name, q))
                out.append({"source": source_name, "id": str(row.get("id", "")), "question": q})

    # Also scan tests/fixtures and data/fixtures for any historical benchmark JSON questions
    for root in (REPO_ROOT / "data/fixtures", REPO_ROOT / "tests/fixtures"):
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.json")):
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            items = obj if isinstance(obj, list) else obj.get("questions", []) if isinstance(obj, dict) else []
            if not isinstance(items, list):
                continue
            for row in items:
                if isinstance(row, dict) and isinstance(row.get("question"), str):
                    src = p.relative_to(REPO_ROOT).as_posix()
                    q = row["question"].strip()
                    if q and (src, q) not in seen:
                        seen.add((src, q))
                        out.append({"source": src, "id": str(row.get("id", "")), "question": q})
    return out


def _collect_historical_corpus_titles_and_texts() -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    p10_reg = REPO_ROOT / "data/evaluation/part-10/registry.json"
    if p10_reg.is_file():
        for rec in json.loads(p10_reg.read_text(encoding="utf-8")):
            fpath = REPO_ROOT / "data/evaluation/part-10" / rec["source_path"]
            text = ""
            if fpath.is_file():
                parsed = parse_bytes(rec["document_id"], rec["document_type"], fpath.read_bytes(), Limits())
                if parsed.status == "SUCCESS":
                    text = project(parsed.blocks)[0]
            docs.append({
                "source": f"part-10/{rec['source_path']}",
                "title": str(rec.get("title", "")),
                "text": text,
            })

    fix_root = REPO_ROOT / "data/fixtures"
    if fix_root.is_dir():
        for p in sorted(fix_root.rglob("*.txt")):
            if p.name == "catalog.txt":
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except OSError:
                continue
            docs.append({
                "source": p.relative_to(REPO_ROOT).as_posix(),
                "title": p.stem,
                "text": txt,
            })
    return docs


def run_audit() -> dict[str, Any]:
    manifest_path = DATASET_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(manifest_path)

    # 1) Verify every manifest file hash
    manifest_mismatches = []
    for rel, exp_sha in manifest["files"].items():
        fpath = DATASET_ROOT / rel
        if not fpath.is_file() or _sha256_file(fpath) != exp_sha:
            manifest_mismatches.append(rel)

    registry = json.loads((DATASET_ROOT / "registry.json").read_text(encoding="utf-8"))
    questions = json.loads((DATASET_ROOT / "questions.json").read_text(encoding="utf-8"))
    labels = json.loads((DATASET_ROOT / "labels.json").read_text(encoding="utf-8"))

    # 2) Parse every corpus file & validate projections and corpus inventory
    projections: dict[str, str] = {}
    inventory_rows = []
    parse_errors = []
    turkish_chars_observed: set[str] = set()
    for rec in registry:
        fpath = DATASET_ROOT / rec["source_path"]
        raw = fpath.read_bytes()
        parsed = parse_bytes(rec["document_id"], rec["document_type"], raw, Limits())
        if parsed.status != "SUCCESS":
            parse_errors.append({"source_path": rec["source_path"], "status": parsed.status})
            continue
        proj, _ = project(parsed.blocks)
        projections[rec["version_id"]] = proj
        for ch in "çğıİöşüÇĞÖŞÜ":
            if ch in proj:
                turkish_chars_observed.add(ch)
        inventory_rows.append({
            "key": rec["key"],
            "source_path": rec["source_path"],
            "title": rec["title"],
            "document_type": rec["document_type"],
            "status": rec["status"],
            "effective_from": rec["effective_from"],
            "effective_to": rec["effective_to"],
            "bytes": len(raw),
            "sha256": rec["sha256"],
            "projection_chars": len(proj),
            "article_count": rec["article_count"],
            "table_count": rec["table_count"],
            "starts_with_fictional_marker": proj.startswith("KURGUSAL TEST BELGESİ"),
        })

    corpus_inventory = {
        "timestamp_utc": _now_iso(),
        "dataset_version": manifest.get("dataset_version"),
        "dataset_manifest_sha256": manifest_sha,
        "total_documents": len(registry),
        "by_format": dict(sorted(Counter(r["document_type"] for r in registry).items())),
        "by_status": dict(sorted(Counter(r["status"] for r in registry).items())),
        "turkish_diacritics_preserved_across_parsers": sorted(turkish_chars_observed),
        "parse_errors": parse_errors,
        "documents": inventory_rows,
    }
    _write_json(OUT_ROOT / "corpus-inventory.json", corpus_inventory)
    _write_json(
        OUT_ROOT / "dataset-manifest.json",
        {
            "timestamp_utc": _now_iso(),
            "dataset_root": "data/evaluation/part-10-1c",
            "manifest_sha256": manifest_sha,
            "verified_files": len(manifest["files"]),
            "mismatches": manifest_mismatches,
            "manifest": manifest,
        },
    )

    # 3) Validate questions & labels cardinality, strata, uniqueness, and exact span offsets
    q_ids = [q["id"] for q in questions]
    l_ids = [l["id"] for l in labels]
    norm_qs = [_norm(q["question"]) for q in questions]
    stratum_counts = Counter(l["stratum"] for l in labels)
    span_errors = []
    schema_errors = []
    if q_ids != l_ids:
        schema_errors.append("Question IDs and Label IDs do not align")
    if len(questions) != 100 or len(set(q_ids)) != 100 or len(set(norm_qs)) != 100:
        schema_errors.append(f"Invalid cardinality/uniqueness: total={len(questions)}, unique_ids={len(set(q_ids))}, unique_norm={len(set(norm_qs))}")
    if dict(stratum_counts) != _EXPECTED_STRATA:
        schema_errors.append(f"Stratum mismatch: got {dict(stratum_counts)}")
    for q in questions:
        if set(q.keys()) != {"id", "question"}:
            schema_errors.append(f"Unexpected keys in questions.json entry {q.get('id')}: {sorted(q.keys())}")

    yes_no_counts = Counter()
    for lbl in labels:
        if lbl["answerable"]:
            if lbl["expected_polarity"] in {"AFFIRMATIVE", "NEGATIVE"}:
                yes_no_counts[lbl["expected_polarity"]] += 1
            if not lbl.get("evidence") or not lbl.get("propositions"):
                schema_errors.append(f"Answerable label missing evidence/propositions: {lbl['id']}")
            for ev in lbl["evidence"]:
                proj = projections.get(ev["version_id"])
                if proj is None:
                    span_errors.append({"id": lbl["id"], "error": "unknown_version_id"})
                    continue
                s, e = int(ev["span"][0]), int(ev["span"][1])
                if not (0 <= s < e <= len(proj)) or proj[s:e] != ev["quote"]:
                    span_errors.append({"id": lbl["id"], "error": "span_quote_mismatch", "span": [s, e]})

    annot_report = {
        "timestamp_utc": _now_iso(),
        "status": "PASS" if (not manifest_mismatches and not parse_errors and not span_errors and not schema_errors) else "FAIL",
        "corpus_document_count": len(registry),
        "corpus_formats": sorted({r["document_type"] for r in registry}),
        "corpus_statuses": sorted({r["status"] for r in registry}),
        "total_questions": len(questions),
        "answerable_questions": sum(1 for l in labels if l["answerable"]),
        "negative_questions": sum(1 for l in labels if not l["answerable"]),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "answerable_yes_no_polarity_counts": dict(sorted(yes_no_counts.items())),
        "manifest_mismatches": manifest_mismatches,
        "parse_errors": parse_errors,
        "span_errors": span_errors,
        "schema_errors": schema_errors,
        "human_review_status": "BLOCKED_NOT_PERFORMED",
    }
    _write_json(OUT_ROOT / "annotation-validation-report.json", annot_report)

    # 4) Independence & Overlap Audit against ALL historical questions and corpora
    hist_questions = _collect_historical_questions()
    hist_docs = _collect_historical_corpus_titles_and_texts()

    hist_raw_set = {h["question"] for h in hist_questions}
    hist_norm_set = {_norm(h["question"]) for h in hist_questions}
    hist_q_toks = [(h, _tokens(h["question"]), _ngrams(h["question"], 3)) for h in hist_questions]

    exact_q_overlaps = 0
    norm_q_overlaps = 0
    max_q_jaccard = 0.0
    max_q_ngram_jaccard = 0.0
    top_q_matches: list[dict[str, Any]] = []

    for q in questions:
        qt = q["question"]
        qn = _norm(qt)
        if qt in hist_raw_set:
            exact_q_overlaps += 1
        if qn in hist_norm_set:
            norm_q_overlaps += 1
        qtok = _tokens(qt)
        qng = _ngrams(qt, 3)
        best_j = 0.0
        best_ng = 0.0
        best_pair: dict[str, Any] | None = None
        for h, htok, hng in hist_q_toks:
            j = _jaccard(qtok, htok)
            ng = _jaccard(qng, hng)
            if j > best_j:
                best_j = j
                best_pair = {
                    "new_id": q["id"],
                    "new_question": qt,
                    "hist_source": h["source"],
                    "hist_id": h["id"],
                    "hist_question": h["question"],
                    "token_jaccard": round(j, 4),
                    "trigram_jaccard": round(ng, 4),
                }
            if ng > best_ng:
                best_ng = ng
        if best_j > max_q_jaccard:
            max_q_jaccard = best_j
        if best_ng > max_q_ngram_jaccard:
            max_q_ngram_jaccard = best_ng
        if best_pair and best_j >= 0.25:
            top_q_matches.append(best_pair)

    top_q_matches.sort(key=lambda x: -x["token_jaccard"])

    # Corpus title & document text overlap
    hist_titles_norm = {_norm(d["title"]) for d in hist_docs}
    hist_doc_toks = [(d, _tokens(d["text"])) for d in hist_docs if d["text"]]
    exact_title_overlaps = 0
    max_doc_jaccard = 0.0
    doc_pair_max: dict[str, Any] | None = None
    for rec in registry:
        if _norm(rec["title"]) in hist_titles_norm:
            exact_title_overlaps += 1
        ntok = _tokens(projections.get(rec["version_id"], ""))
        for hd, htok in hist_doc_toks:
            j = _jaccard(ntok, htok)
            if j > max_doc_jaccard:
                max_doc_jaccard = j
                doc_pair_max = {
                    "new_doc": rec["source_path"],
                    "new_title": rec["title"],
                    "hist_doc": hd["source"],
                    "hist_title": hd["title"],
                    "token_jaccard": round(j, 4),
                }

    indep_status = (
        "PASS"
        if exact_q_overlaps == 0 and norm_q_overlaps == 0 and exact_title_overlaps == 0 and max_q_jaccard < 0.65
        else "FAIL"
    )
    indep_report = {
        "timestamp_utc": _now_iso(),
        "status": indep_status,
        "historical_questions_compared": len(hist_questions),
        "historical_documents_compared": len(hist_docs),
        "new_questions_count": len(questions),
        "new_documents_count": len(registry),
        "exact_question_overlaps": exact_q_overlaps,
        "normalized_question_overlaps": norm_q_overlaps,
        "exact_document_title_overlaps": exact_title_overlaps,
        "max_question_jaccard": round(max_q_jaccard, 4),
        "max_question_trigram_jaccard": round(max_q_ngram_jaccard, 4),
        "max_document_token_jaccard": round(max_doc_jaccard, 4),
        "closest_document_pair": doc_pair_max,
        "closest_question_pairs_jaccard_ge_0_25": top_q_matches[:10],
        "authoring_disclosure": (
            "Authored by an isolated same-workflow AI subagent prohibited from inspecting "
            "src/rag_chatbot/{factual_verification,question_analysis,evidence_bundles,grounded/} "
            "or data/evaluation/part-10/. Independent external human review remains BLOCKED_NOT_PERFORMED."
        ),
    }
    _write_json(OUT_ROOT / "dataset-independence-audit.json", indep_report)

    summary = {
        "annotation_status": annot_report["status"],
        "independence_status": indep_report["status"],
        "documents": len(registry),
        "questions": len(questions),
        "exact_q_overlaps": exact_q_overlaps,
        "norm_q_overlaps": norm_q_overlaps,
        "max_q_jaccard": indep_report["max_question_jaccard"],
        "max_doc_jaccard": indep_report["max_document_token_jaccard"],
        "span_errors": len(span_errors),
        "schema_errors": schema_errors,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if annot_report["status"] != "PASS" or indep_report["status"] != "PASS":
        raise RuntimeError(f"PART 10.1c dataset audit failed: {summary}")
    return summary


if __name__ == "__main__":
    run_audit()
