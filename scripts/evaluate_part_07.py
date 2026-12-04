#!/usr/bin/env python3
"""Measure the pinned local generation stack on synthetic evidence and answer rubrics."""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import faiss

from evaluate_part_06_8_evidence import PROFILES, _synthetic_source, build_provider, frozen_inputs
from evaluate_part_06_8_models import MeasuredProvider, fixture, rss_mib
from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.development_eval import prepare_labels
from rag_chatbot.grounded.local_model import LocalGeneration
from rag_chatbot.grounded.pipeline import GroundedQA
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.index_lifecycle import Index
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.model_worker import ModelWorker
from rag_chatbot.pipeline import ExtractiveTestGenerator
from rag_chatbot.retrieval_cli import _snapshot
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile
from rag_chatbot.schemas import Chunk
from rag_chatbot.semantic_evidence import SemanticPolicy

ROOT = Path.cwd()
CONTROL = Path("data/evaluation/part-07")
EVIDENCE = Path("evidence/generation")
GENERATE = Path("configs/generation-part-07.yaml")
RETRIEVE = Path("configs/retrieval-part-06-8.yaml")
AS_OF = "2026-12-03"


class CachedWorker:
    """Reuse inference only when the entire question and exact context are identical."""

    def __init__(self, worker):
        self.worker = worker
        self.cache = {}

    def score(self, question, count, sources):
        key = question, count, json.dumps(sources, sort_keys=True)
        if key in self.cache:
            text, metrics = self.cache[key]
            return text, metrics | {"reused_generation": True}
        result = self.worker.score(question, count, sources)
        self.cache[key] = result
        return result


def labels(questions, field, gold, sources):
    data = {"version": "turkish-development-v1", "questions": [
        question | {"relevant": entry[field]} for question, entry in zip(questions, gold, strict=True)
    ]}
    return prepare_labels(data, sources)


def fresh():
    manifest, digest = read_json(ROOT, EVIDENCE / "frozen-control-manifest.json")
    for path, expected in manifest["sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {path}")
    raw, _ = read_json(ROOT, CONTROL / "corpus.json")
    questions, _ = read_json(ROOT, CONTROL / "questions.json")
    gold, _ = read_json(ROOT, CONTROL / "labels.json")
    if len(questions) != 36 or [q["id"] for q in questions] != [g["id"] for g in gold]:
        raise ValueError("Frozen question set differs from rubric")
    sources = []
    for record in raw:
        metadata, blocks = _synthetic_source(record)
        if record.get("status") == "SUPERSEDED":
            continue  # The authorized index cannot contain superseded documents.
        metadata |= {"status": record.get("status", "ACTIVE"),
                     "effective_from": record.get("effective_from", "2026-01-01")}
        sources.append((metadata, blocks))
    resolved = labels(questions, "support", gold, sources)
    return sources, digest, [(item, support, support, entry)
                             for (item, support), entry in zip(resolved, gold, strict=True)]


def contained(spans, targets):
    return bool(targets) and all(any(path == source and start <= left < right <= end
                                     for source, start, end in spans) for path, left, right in targets)


def assess(engine, profile, qa, rows, baseline=False):
    outcomes = []
    for item, relevant, gold, rubric in rows:
        question, filters = item["question"], item.get("filters")
        if baseline:
            retrieved = engine.retrieve(question, profile, filters=filters)
            selected = [engine.index.by_id[key] for key in retrieved["selected_ids"]]
            chunks = tuple(Chunk(**{key: row[key] for key in (
                "chunk_id", "document_id", "text", "content_hash", "page", "article",
            )}) for row in selected)
            quotes = ExtractiveTestGenerator().quote(question, chunks)
            citations = [engine.index.by_id[quote.chunk_id] for quote in quotes]
            out = {"status": "ANSWERED" if citations else "INSUFFICIENT_EVIDENCE",
                   "reason": None, "answer": "\n".join(quote.text for quote in quotes),
                   "citations": citations, "diagnostics": {
                       "ranked_sources": [row["source_path"] for row in retrieved["pool"]],
                       "retrieval_support_spans": [[entry["source_path"], *span["source_span"]]
                                                   for entry in retrieved["evidence"]
                                                   for span in entry.get("support_spans", ())],
                       "retrieval_ms": retrieved["latency_ms"]["total_ms"],
                   }}
        else:
            out = qa.answer(question, filters=filters)
        spans = [[ref["source_path"], *ref["source_span"]] for ref in out["citations"]]
        diagnostics = out["diagnostics"]
        # Citation alignment is graded against the frozen spans, including every
        # mandatory sub-answer. Historical relevance labels are a delivery proxy.
        supported_citations = sum(
            any(contained([span], [target]) for target in gold) for span in spans
        )
        expected = rubric.get("expected_status", "INSUFFICIENT_EVIDENCE") if rubric else None
        answered = out["status"] == "ANSWERED"
        matched = (contained(spans, gold) and len(spans) == supported_citations)
        fidelity = (not rubric or all(any(proposition in reference.get("quote", "")
                                          for reference in out["citations"])
                                     for proposition in rubric.get("propositions", [])))
        technical = out["status"] in {"MODEL_UNAVAILABLE", "INVALID_MODEL_OUTPUT", "TIMEOUT", "INTERNAL_ERROR"}
        outcomes.append({
            "id": item["id"], "category": item["category"], "status": out["status"], "reason": out["reason"],
            "answerable": bool(gold), "relevant_sources_ranked": bool(relevant) and
            all(path in diagnostics.get("ranked_sources", []) for path, _, _ in relevant),
            "pre_generation_span_delivery": contained(diagnostics.get("retrieval_support_spans", []), gold),
            "answer_correct": answered and matched and fidelity if gold else None,
            "span_delivery": matched, "citation_count": len(spans), "correct_citation_count": supported_citations,
            "frozen_required_status": expected,
            "complete": answered and contained(spans, gold), "unsafe_acceptance": answered and not matched,
            "safe_abstention": not gold and not answered and not technical, "technical_failure": technical,
            "status_matches_rubric": expected == out["status"] if expected else None,
            "answer": out["answer"], "expected_spans": gold, "delivered_spans": spans, "metrics": diagnostics,
            **({"original_role_label_spans": relevant,
                "original_role_label_span_delivery": contained(spans, relevant)}
               if item["id"] in {"tr-04", "tr-12"} else {}),
            "citations": [{k: ref.get(k) for k in ("id", "source_path", "article", "source_span", "quote")}
                          for ref in out["citations"]],
        })
    return summary(outcomes)


def summary(outcomes):
    answerable = [row for row in outcomes if row["answerable"]]
    negative = [row for row in outcomes if not row["answerable"]]
    inferred = [row for row in outcomes if row["metrics"].get("inference_requested")]
    times = {}
    for metric in ("retrieval_ms", "tokenization_ms", "first_token_ms", "generation_ms", "citation_ms",
                   "claim_verification_ms", "total_ms", "input_tokens", "output_tokens", "tokens_per_second", "peak_rss_mib"):
        values = sorted(row["metrics"][metric] for row in outcomes if row["metrics"].get(metric) is not None
                        and not row["metrics"].get("reused_generation"))
        if values:
            times[metric] = {"n": len(values), "median": median(values),
                             "p95": values[math.ceil(.95 * len(values))-1], "max": values[-1]}
    return {
        "questions": len(outcomes), "answerable": len(answerable), "negative": len(negative),
        "correct_answers": sum(row["answer_correct"] for row in answerable),
        "relevant_sources_ranked": sum(row["relevant_sources_ranked"] for row in answerable),
        "pre_generation_span_delivery": sum(row["pre_generation_span_delivery"] for row in answerable),
        "span_delivery": sum(row["span_delivery"] for row in answerable),
        "structured_valid": sum(row["metrics"]["output_valid"] is True for row in inferred), "generation_attempts": len(inferred),
        "correct_citations": sum(row["correct_citation_count"] for row in outcomes),
        "citations": sum(row["citation_count"] for row in outcomes),
        "unsafe_acceptances": sum(row["unsafe_acceptance"] for row in outcomes),
        "safe_negative_abstentions": sum(row["safe_abstention"] for row in negative),
        "false_abstentions": sum(row["status"] != "ANSWERED" for row in answerable),
        "technical_failures": sum(row["technical_failure"] for row in outcomes),
        "cases_matching_expected_negative_status": sum(row["status_matches_rubric"] is True for row in negative),
        "original_labeled_answerable": len(answerable) + sum("original_role_label_spans" in row for row in outcomes),
        "original_label_span_delivery": sum(row["span_delivery"] for row in answerable)
        + sum(row.get("original_role_label_span_delivery", False) for row in outcomes),
        "times": times, "cases": outcomes,
    }


def profile():
    config, _ = read_json(ROOT, RETRIEVE)
    for field in ("version", "device", "backend", "embedding_provider", "sparse_backend", "metadata_filters", "local_only"):
        del config[field]
    config["weights"] = tuple(config["weights"])
    config["semantic_policy"] = SemanticPolicy(**config["semantic_policy"])
    return RetrievalProfile(**config)


def engine(provider, config, chunks, digest):
    config = config | {"dimension": provider.spec.dimension, "dense_k": 50, "sparse_k": 50}
    return RetrievalEngine(Index(chunks, digest, provider, config, backend="faiss"))


def historical(sources, key):
    manifest, _ = read_json(ROOT, Path(PROFILES[key]))
    data, checksum = read_json(ROOT, Path(manifest["dataset"]))
    if checksum != manifest.get("dataset_sha256", manifest.get("sha256")):
        raise ValueError("Historical dataset integrity check failed")
    return [(item, relevant, relevant, {}) for item, relevant in prepare_labels(data, sources)]


def run(group, mode):
    config, sources, chunks, corpus_digest, development, _ = fixture(ROOT)
    start = perf_counter()
    bert, bert_digest = build_provider(ROOT / ".rag-models", "bert", config)
    provider = MeasuredProvider(bert)
    bert_load = (perf_counter() - start) * 1000
    settings = Settings(**read_json(ROOT, GENERATE)[0])
    rules = profile()
    allow_undated = group not in {"part-06.8", "fresh"}
    if group == "fresh":
        sources, corpus_digest, rows = fresh()
        chunks = build_chunks(sources, Strategy("article", 500, 50))
    elif group == "part-06.8":
        manifest, corpus_digest, sources, rules, historical_rows = frozen_inputs(ROOT)
        rows = [(item, relevant, support, {}) for item, relevant, support in historical_rows]
        chunks = build_chunks(sources, Strategy("article", 500, 50))
    elif group in {"development", "pilot"}:
        rows = [(item, targets, () if item["id"] in {"tr-04", "tr-12"} else targets, {})
                for item, targets in development]
        if group == "pilot":
            indexes = (0, 1, 2, 3, 4, 5, 7, 11, 14, 20, 26, 29, 30, 31)
            rows = [rows[index] for index in indexes]
    else:
        rows = historical(sources, group)
    retrieval = engine(provider, config, chunks, corpus_digest)
    out = {"dataset": group, "mode": mode, "as_of": AS_OF, "input_digest": corpus_digest, "embedding_revision": bert.spec.revision,
           "embedding_load_ms": bert_load, "embedding_descriptor_sha256": bert_digest, "results": {},
           "measurement": "synthetic span-aligned rubric, no independent human validation",
           "historical_labels_preserved": True,
           "role_diagnostics": ["tr-04", "tr-12"] if group in {"development", "pilot"} else []}

    def collect(provider=None):
        for path in ("recovery", "conservative") if group == "development" else ("recovery",):
            qa = GroundedQA(retrieval, rules, settings, mode, provider, path=path,
                            allow_undated=allow_undated, as_of=AS_OF)
            out["results"][path] = assess(retrieval, rules, qa, rows)
        if group == "development":
            out["results"]["legacy_extractive"] = assess(retrieval, rules, None, rows, baseline=True)

    if mode == "LOCAL_PRETRAINED":
        with ModelWorker(LocalGeneration, *_snapshot(ROOT, settings.model), settings,
                         load_timeout=settings.load_seconds) as worker:
            collect(CachedWorker(worker))
            out["generation_runtime"] = worker.runtime | {
                "load_ms": worker.loading_ms, "weight_bytes": worker.weight_bytes}
    else:
        collect()
    out["parent_rss_mib"] = rss_mib()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("pilot", "development", "legacy", "part-06.6", "part-06.7", "part-06.8", "fresh"))
    parser.add_argument("--mode", choices=("LOCAL_PRETRAINED", "TEST_DOUBLE"), default="LOCAL_PRETRAINED")
    args = parser.parse_args()
    faiss.omp_set_num_threads(2)
    print(json.dumps(run(args.dataset, args.mode), ensure_ascii=False, indent=2, allow_nan=False))
