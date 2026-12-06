#!/usr/bin/env python3
"""Audit independence, zero overlap, parser validity, and manifest integrity of data/evaluation/part-10-1d."""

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
sys.path.insert(0, str(REPO_ROOT / "src"))

from rag_chatbot.advanced_chunks import project
from rag_chatbot.document_input import Limits
from rag_chatbot.document_parsers import parse_bytes

FRESH_ROOT = REPO_ROOT / "data/evaluation/part-10-1d"
OUT_DIR = REPO_ROOT / "evidence/targeted-remediation-part-10-1d"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("i̇", "i").split())


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-zçğıöşü0-9]{3,}", _norm(text)))


def _jaccard(a: set[str], b: set[str]) -> float:
    return (len(a & b) / len(a | b)) if (a or b) else 0.0


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((FRESH_ROOT / "manifest.json").read_text(encoding="utf-8"))
    registry = json.loads((FRESH_ROOT / "registry.json").read_text(encoding="utf-8"))
    questions = json.loads((FRESH_ROOT / "questions.json").read_text(encoding="utf-8"))
    labels = json.loads((FRESH_ROOT / "labels.json").read_text(encoding="utf-8"))

    # 1. Verify manifest SHA-256 for every listed file
    manifest_mismatches: list[str] = []
    for rel, exp_sha in manifest["files"].items():
        p = FRESH_ROOT / rel
        if not p.is_file() or _sha256_file(p) != exp_sha:
            manifest_mismatches.append(rel)

    # 2. Verify all 20 documents parse and all gold spans match canonical projection verbatim
    proj_by_ver: dict[str, tuple[str, str]] = {}
    parse_errors: list[str] = []
    for rec in registry:
        raw = (FRESH_ROOT / rec["source_path"]).read_bytes()
        res = parse_bytes(rec["document_id"], rec["document_type"], raw, Limits())
        if res.status != "SUCCESS":
            parse_errors.append(f"{rec['source_path']}:{res.status}")
            continue
        proj, _ = project(res.blocks)
        proj_by_ver[rec["version_id"]] = (proj, rec["document_type"])

    span_errors: list[str] = []
    wrapped_pdf_gold = 0
    multiline_xlsx_gold = 0
    for lbl in labels:
        for ev in lbl.get("evidence", []):
            vid = ev["version_id"]
            if vid not in proj_by_ver:
                span_errors.append(f"{lbl['id']}:missing_version:{vid}")
                continue
            proj, dtype = proj_by_ver[vid]
            s0, s1 = int(ev["span"][0]), int(ev["span"][1])
            actual = proj[s0:s1]
            if actual != ev["quote"]:
                span_errors.append(f"{lbl['id']}:quote_mismatch")
            if dtype == "pdf" and "\n" in actual:
                wrapped_pdf_gold += 1
            if dtype == "xlsx" and "\n" in actual:
                multiline_xlsx_gold += 1

    # 3. Independence & overlap audit against PART 06/07 fixtures, PART 10, and PART 10.1c
    prior_questions: list[tuple[str, str]] = []
    prior_titles: list[tuple[str, str]] = []
    prior_doc_shas: set[str] = set()

    for tag, ddir in (("part-10", REPO_ROOT / "data/evaluation/part-10"), ("part-10-1c", REPO_ROOT / "data/evaluation/part-10-1c")):
        if (ddir / "questions.json").is_file():
            for q in json.loads((ddir / "questions.json").read_text(encoding="utf-8")):
                prior_questions.append((f"{tag}:{q['id']}", q["question"]))
        if (ddir / "registry.json").is_file():
            for r in json.loads((ddir / "registry.json").read_text(encoding="utf-8")):
                prior_titles.append((f"{tag}:{r['key']}", r["title"]))
                prior_doc_shas.add(r["sha256"])

    # Also check synthetic fixtures (PART 06/07)
    for p in (REPO_ROOT / "data/fixtures/synthetic").rglob("*"):
        if p.is_file():
            prior_doc_shas.add(_sha256_file(p))

    fresh_doc_shas = {r["sha256"] for r in registry}
    sha_overlap = sorted(fresh_doc_shas & prior_doc_shas)

    exact_q_overlap: list[dict[str, Any]] = []
    max_q_jacc = 0.0
    max_q_pair: dict[str, Any] | None = None
    prior_q_sets = [(pid, pq, _token_set(pq)) for pid, pq in prior_questions]
    for fq in questions:
        fn = _norm(fq["question"])
        fs = _token_set(fq["question"])
        for pid, pq, ps in prior_q_sets:
            if fn == _norm(pq):
                exact_q_overlap.append({"fresh": fq["id"], "prior": pid})
            jc = _jaccard(fs, ps)
            if jc > max_q_jacc:
                max_q_jacc = jc
                max_q_pair = {"fresh_id": fq["id"], "prior_id": pid, "jaccard": round(jc, 4), "fresh_q": fq["question"], "prior_q": pq}

    max_title_jacc = 0.0
    max_title_pair: dict[str, Any] | None = None
    prior_t_sets = [(pid, pt, _token_set(pt)) for pid, pt in prior_titles]
    for r in registry:
        fs = _token_set(r["title"])
        for pid, pt, ps in prior_t_sets:
            jc = _jaccard(fs, ps)
            if jc > max_title_jacc:
                max_title_jacc = jc
                max_title_pair = {"fresh_key": r["key"], "prior_key": pid, "jaccard": round(jc, 4), "fresh_title": r["title"], "prior_title": pt}

    stratum_counts = dict(Counter(l["stratum"] for l in labels))
    format_counts = dict(Counter(r["document_type"] for r in registry))
    status_counts = dict(Counter(r["status"] for r in registry))
    yes_no_counts = dict(Counter(l["expected_polarity"] for l in labels if l["answerable"]))

    passed = (
        not manifest_mismatches
        and not parse_errors
        and not span_errors
        and not sha_overlap
        and not exact_q_overlap
        and max_q_jacc < 0.55
        and len(registry) == 20
        and len(questions) == 100
        and len(labels) == 100
        and wrapped_pdf_gold >= 5
        and multiline_xlsx_gold >= 4
    )

    audit = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": "data/evaluation/part-10-1d",
        "manifest_sha256": _sha256_file(FRESH_ROOT / "manifest.json"),
        "all_checks_passed": passed,
        "document_count": len(registry),
        "question_count": len(questions),
        "label_count": len(labels),
        "format_counts": format_counts,
        "document_status_counts": status_counts,
        "stratum_counts": stratum_counts,
        "answerable_polarity_counts": yes_no_counts,
        "wrapped_pdf_gold_spans_with_newlines": wrapped_pdf_gold,
        "multiline_xlsx_gold_spans_with_newlines": multiline_xlsx_gold,
        "manifest_mismatches": manifest_mismatches,
        "parse_errors": parse_errors,
        "span_errors": span_errors,
        "corpus_sha256_overlap_with_prior": sha_overlap,
        "exact_question_overlap_with_prior": exact_q_overlap,
        "max_question_token_jaccard_vs_prior": round(max_q_jacc, 4),
        "max_question_pair": max_q_pair,
        "max_title_token_jaccard_vs_prior": round(max_title_jacc, 4),
        "max_title_pair": max_title_pair,
        "isolated_author_subagent_used": True,
    }
    (OUT_DIR / "fresh-dataset-independence-audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "fresh-dataset-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("all_checks_passed", "document_count", "question_count", "format_counts", "wrapped_pdf_gold_spans_with_newlines", "multiline_xlsx_gold_spans_with_newlines", "max_question_token_jaccard_vs_prior", "span_errors")}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
