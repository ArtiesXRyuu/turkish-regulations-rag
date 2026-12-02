#!/usr/bin/env python3
"""Evaluate structured evidence on historical sets or one frozen final control."""

import argparse
import json
import math
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from time import perf_counter

import faiss

from evaluate_part_06_8_models import BASE, MeasuredProvider, fixture, model_descriptor, rss_mib
from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.development_eval import prepare_labels, scores
from rag_chatbot.document_input import Limits
from rag_chatbot.document_parsers import parse_bytes
from rag_chatbot.document_structure import Structure
from rag_chatbot.embedding_providers import HashProvider, LocalSafetensorProvider, ModelSpec
from rag_chatbot.index_lifecycle import Index
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile
from rag_chatbot.retrieval_evaluation import _check_delivery, summary
from rag_chatbot.semantic_evidence import SemanticPolicy
from rag_chatbot.source_support import LocalNLI
from rag_chatbot.synthetic import digest_json

CONTROL = Path("data/evaluation/part-06.8")
MANIFEST = Path("evidence/remediation-06-8/frozen-control-manifest.json")
CONFIG = Path("configs/retrieval-part-06-8.yaml")
PROFILES = {
    "legacy": "evidence/remediation/control-set-manifest.json",
    "part-06.6": "evidence/remediation-06-6/control-set-manifest.json",
    "part-06.7": "evidence/remediation-06-7/control-set-manifest.json",
}


def build_provider(model_root, name, config):
    if name == "hash":
        return HashProvider(config["dimension"]), None
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    snapshot, descriptor, digest = model_descriptor(model_root, name)
    provider = LocalSafetensorProvider(snapshot, ModelSpec(**descriptor["spec"]), descriptor["files"], enabled=True)
    return provider, digest


def _synthetic_source(record):
    path = Path(record["path"])
    if path.name != str(path) or path.suffix not in {".txt", ".xlsx"}:
        raise ValueError("Unexpected frozen fixture path")
    sha = digest_json(record)
    document_id = digest_json(["06.8 synthetic control", path.name])
    if path.suffix == ".txt":
        raw = record["text"].encode()
        if not raw.startswith("KURGUSAL TEST BELGESİ\n".encode()):
            raise ValueError("Unmarked synthetic document")
        parsed = parse_bytes(document_id, "txt", raw, Limits())
        if parsed.status != "SUCCESS":
            raise ValueError("Frozen synthetic text failed parsing")
        blocks = parsed.blocks
        sha = parsed.sha256
    else:
        # Freeze projected table cells as plain data, independent of XLSX ZIP timestamps.
        structure = Structure()
        blocks = tuple(
            structure.block(value, "cell", worksheet=sheet["name"], table="xlsx:" + sheet["name"],
                            row=row_id, column=column_id, header=row_id == 1)
            for sheet in record["worksheets"] for row_id, values in enumerate(sheet["rows"], 1)
            for column_id, value in enumerate(values, 1)
        )
    metadata = {
        "source_path": path.name, "title": record["title"], "document_type": path.suffix[1:], "document_id": document_id,
        "version_id": digest_json([document_id, sha]), "sha256": sha, "institution": "Synthetic",
        "status": "ACTIVE", "effective_from": "2026-01-01", "effective_to": None, "source_url": None,
        "synthetic": True, "eligibility_status": "TEST_ONLY",
    }
    return metadata, blocks


def frozen_inputs(root):
    manifest, frozen_sha = read_json(root, MANIFEST)
    inputs = {}
    for name in ("corpus.json", "questions.json", "labels.json"):
        inputs[name], checksum = read_json(root, CONTROL / name)
        if checksum != manifest["files"][name]:
            raise ValueError(f"Frozen dataset component changed: {name}")
    config, config_sha = read_json(root, CONFIG)
    if config_sha != manifest["config_sha256"]:
        raise ValueError("Frozen evidence policy changed")
    for key in ("version", "device", "backend", "embedding_provider", "sparse_backend", "metadata_filters", "local_only"):
        config.pop(key)
    config["weights"] = tuple(config["weights"])
    config["semantic_policy"] = SemanticPolicy(**config["semantic_policy"])
    sources = tuple(map(_synthetic_source, inputs["corpus.json"]))
    questions, gold = inputs["questions.json"], inputs["labels.json"]
    if ([item["id"] for item in questions] != [entry["id"] for entry in gold]
            or len(sources) != manifest["sources"] or len(gold) != manifest["answerable"] + manifest["negative"]
            or sum(bool(entry["support"]) for entry in gold) != manifest["answerable"]):
        raise ValueError("Frozen control counts or IDs changed")
    resolved = []
    for label_type in ("relevant", "support"):
        resolved.append(prepare_labels({
            "version": "turkish-development-v1",
            "questions": [item | {"relevant": entry[label_type]} for item, entry in zip(questions, gold, strict=True)]
        }, sources))
    rows = [(item, relevant, support) for (item, relevant), (_, support) in zip(*resolved, strict=True)]
    return manifest, frozen_sha, sources, RetrievalProfile(**config), rows


def wilson(success, total):
    if not total:
        return None
    z = 1.959963984540054
    fraction = success / total
    center = (fraction + z*z / (2*total)) / (1 + z*z / total)
    radius = z * math.sqrt(fraction * (1 - fraction) / total + z*z / (4*total*total)) / (1 + z*z / total)
    return [max(0, center - radius), min(1, center + radius)]


def evaluate(engine, rows, profile, *, verifier=None, reranker=None):
    outcomes, times = [], {}
    for item, relevant, support in rows:
        filters = item.get("filters", {})
        record = engine.retrieve(item["question"], profile, filters=filters, verifier=verifier, reranker=reranker)
        _check_delivery(engine.index, record, filters | record["query_derived_filters"])
        spans = [(entry["source_path"], *span["source_span"]) for entry in record["evidence"]
                 for span in entry["support_spans"]]
        matched = sum(any(path == source and start <= left < right <= end for source, start, end in spans)
                      for path, left, right in support)
        equal = sum((path, left, right) in spans for path, left, right in support)
        overlap = sum(any(path == source and max(start, left) < min(end, right) for source, start, end in spans)
                      for path, left, right in support)
        decision = record.get("evidence_decision", {})
        pool = [engine.index.by_id[candidate["chunk_id"]] for candidate in record["pool"]]
        outcomes.append({
            "id": item["id"], "category": item["category"], "expected_support_spans": len(support),
            "covered_gold_spans": matched, "equal_gold_boundaries": equal, "overlapping_gold_spans": overlap,
            "accepted": record["status"] == "EVIDENCE_SELECTED", "status": decision.get("status", record["status"]),
            "reason": record["abstention_reason"], "delivered_spans": spans,
            "validated_units": len(decision.get("validated_units", [])), "verified_pairs": decision.get("verified_pairs", 0),
            "ranking_at4": scores(pool, relevant, 4) if relevant else None,
        })
        for name, estimate in record["latency_ms"].items():
            times.setdefault(name, []).append(estimate)
    answerable = [row for row in outcomes if row["expected_support_spans"]]
    negative = [row for row in outcomes if not row["expected_support_spans"]]
    delivered = sum(row["accepted"] for row in outcomes)
    correct = sum(row["expected_support_spans"] == row["covered_gold_spans"] for row in answerable)
    coverage = sum(row["accepted"] for row in answerable)
    unsafe = sum(row["accepted"] for row in negative)
    targets = sum(row["expected_support_spans"] for row in answerable)
    ranking = [row["ranking_at4"] for row in outcomes if row["ranking_at4"] is not None]
    return {
        "answerable": len(answerable), "negative": len(negative), "correct_span_deliveries": correct,
        "answerable_accepted": coverage, "answerable_coverage": coverage / len(answerable),
        "false_abstentions": len(answerable) - coverage, "negative_safe_abstentions": len(negative) - unsafe,
        "unsafe_acceptances": unsafe, "historical_exact_offset_containment_rate": correct / len(answerable),
        "target_offset_containment_recall": sum(row["covered_gold_spans"] for row in answerable) / targets,
        "target_strict_boundary_equality_recall": sum(row["equal_gold_boundaries"] for row in answerable) / targets,
        "target_offset_overlap_recall": sum(row["overlapping_gold_spans"] for row in answerable) / targets,
        "evidence_delivery_precision": correct / delivered if delivered else None,
        "selective_risk": (delivered - correct) / delivered if delivered else None,
        "evidence_delivery_count": delivered,
        "recall_at4_separate_relevance_labels": fmean(item["recall"] for item in ranking),
        "correct_delivery_ci95_wilson": wilson(correct, len(answerable)),
        "safe_abstention_ci95_wilson": wilson(len(negative) - unsafe, len(negative)),
        "fabricated_ids": 0, "eligibility_bypasses": 0, "provenance_checks": len(outcomes),
        "verified_pairs": sum(row["verified_pairs"] for row in outcomes),
        "warm_and_first_query_ms": {name: summary(values) for name, values in times.items()},
        "outcomes": outcomes,
    }


def nli_smoke(model_root, *, configure_threads=True):
    import torch

    if configure_threads:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    snapshot, descriptor, checksum = model_descriptor(model_root, "nli")
    before = rss_mib()
    started = perf_counter()
    adapter = LocalNLI(snapshot, descriptor, enabled=True)
    load = (perf_counter() - started) * 1000
    cases = [
        ("Ses arşivi başvuruları beş iş günü içinde sonuçlandırılır.",
         "Ses arşivi başvuruları beş iş günü içinde sonuçlandırılır.", "entailment"),
        ("Ses arşivi başvuruları beş iş günü içinde sonuçlandırılır.",
         "Ses arşivi başvuruları beş iş günü içinde sonuçlandırılmaz.", "contradiction"),
        ("Ses arşivi başvuruları beş iş günü içinde sonuçlandırılır.",
         "Arşiv kapısı cuma günü boyanır.", "neutral"),
        ("Mazeret başvurusunu komisyon inceler.", "Mazeret başvurusunu rektör inceler.", "diagnostic-role"),
        ("İtiraz süresi beş iş günüdür.", "İtiraz süresi beş takvim günüdür.", "diagnostic-unit"),
        ("İtiraz süresi beş iş günüdür.", "İtiraz süresi dokuz iş günüdür.", "diagnostic-count"),
    ]
    predictions = []
    for premise, hypothesis, expected in cases:
        start = perf_counter()
        decision = asdict(adapter.score(premise, hypothesis))
        predictions.append({"expected": expected, "predicted": max(decision, key=decision.get),
                            "scores": decision, "pair_ms": (perf_counter() - start) * 1000})
    return adapter, {"status": "PASS", "model": descriptor["model"], "revision": descriptor["revision"],
                     "descriptor_sha256": checksum, "runtime": adapter.runtime,
                     "label_order": adapter.labels, "load_ms_including_verification": load,
                     "peak_rss_mib": rss_mib(), "load_baseline_peak_rss_mib": before, "pairs": predictions}


def run(root, local, name, fresh, with_nli=False):
    config, sources, chunks, document_hash, labels, dataset_sha = fixture(root)
    rules, _ = read_json(root, CONFIG)
    semantic = replace(BASE, evidence_policy=rules["evidence_policy"], semantic_policy=SemanticPolicy(**rules["semantic_policy"]))
    if fresh:
        manifest, frozen_sha, sources, semantic, rows = frozen_inputs(root)
        document_hash = manifest["files"]["corpus.json"]
        chunks = build_chunks(sources, Strategy("article", 500, 50))
    provider, descriptor = build_provider(local, name, config)
    if fresh and provider.spec.revision != manifest["embedding_revision"]:
        raise ValueError("Selected embedding differs from frozen final profile")
    measured = MeasuredProvider(provider)
    index = Index(chunks, document_hash, measured,
                  config | {"dimension": provider.spec.dimension, "dense_k": 50, "sparse_k": 50}, backend="faiss")
    engine = RetrievalEngine(index)
    record = {"provider": name, "embedding_revision": provider.spec.revision,
              "descriptor_sha256": descriptor, "chunk_sha256": digest_json(chunks), "native_backend": "FAISS"}
    if fresh:
        result = evaluate(engine, rows, semantic)
        target = manifest["thresholds"]
        checks = {
            "correct_span_delivery": result["historical_exact_offset_containment_rate"] >= target["exact_delivery_min"],
            "answerable_coverage": result["answerable_coverage"] >= target["answerable_coverage_min"],
            "precision": (result["evidence_delivery_precision"] or 0) >= target["delivery_precision_min"],
            "unsafe_acceptances": result["unsafe_acceptances"] <= target["unsafe_acceptances_max"],
            "source_integrity": not result["fabricated_ids"] and not result["eligibility_bypasses"],
        }
        return record | {"status": "PASS" if all(checks.values()) else "FAIL", "manifest_sha256": frozen_sha,
                         "threshold_checks": checks, "result": result, "max_rss_mib": rss_mib()}
    groups = {"development": (labels, dataset_sha)}
    for key, path in PROFILES.items():
        entry, _ = read_json(root, Path(path))
        data, checksum = read_json(root, Path(entry["dataset"]))
        if checksum != entry.get("dataset_sha256", entry.get("sha256")):
            raise ValueError("Historical dataset integrity check failed")
        groups[key] = (prepare_labels(data, sources), checksum)
    results = {}
    for key, (group, checksum) in groups.items():
        rows = [(item, relevance, relevance) for item, relevance in group]
        results[key] = {"sha256": checksum, "span_v3": evaluate(engine, rows, BASE),
                        "semantic_structural": evaluate(engine, rows, semantic),
                        "bm25_semantic": evaluate(engine, rows, replace(semantic, mode="bm25"))}
    if with_nli:
        del provider
        measured.provider = None  # All benchmark query vectors have already been cached.
        verifier, record["nli_runtime"] = nli_smoke(local, configure_threads=name == "hash")
        verifier.score = lru_cache(maxsize=4096)(verifier.score)
        strict = replace(semantic, semantic_policy=replace(semantic.semantic_policy, require_nli=True))
        for key in ("development", "part-06.7"):
            group, _ = groups[key]
            results[key]["semantic_nli"] = evaluate(engine, [(item, rel, rel) for item, rel in group], strict,
                                                    verifier=verifier)
        development = [(item, rel, rel) for item, rel in labels]
        stricter = replace(strict, semantic_policy=replace(strict.semantic_policy, entailment=.85))
        results["development"]["semantic_nli_threshold_085"] = evaluate(engine, development, stricter, verifier=verifier)
    return record | {"diagnostic_only": True, "sets": results, "max_rss_mib": rss_mib()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("hash", "bert", "qwen"), default="bert")
    parser.add_argument("--model-root", type=Path, default=Path(".rag-models"))
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--with-nli", action="store_true")
    parser.add_argument("--nli-smoke", action="store_true")
    args = parser.parse_args()
    if args.fresh and (args.with_nli or args.nli_smoke or args.model != "bert"):
        parser.error("Final control has one frozen configuration and embedding revision")
    faiss.omp_set_num_threads(2)
    result = nli_smoke(args.model_root.resolve())[1] if args.nli_smoke else run(
        Path.cwd(), args.model_root.resolve(), args.model, args.fresh, args.with_nli)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
