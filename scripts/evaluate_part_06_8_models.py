#!/usr/bin/env python3
"""Run one matched CPU embedding or reranking experiment and emit JSON."""

import argparse
import json
import math
import resource
from dataclasses import asdict, replace
from gc import collect
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import faiss

from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.development_eval import prepare_labels
from rag_chatbot.embedding_providers import HashProvider, LocalSafetensorProvider, ModelOffsets, ModelSpec
from rag_chatbot.index_lifecycle import Index
from rag_chatbot.indexing_corpus import load_development, read_json
from rag_chatbot.reranking import LocalBGEReranker
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile
from rag_chatbot.retrieval_evaluation import _profile, summary
from rag_chatbot.synthetic import digest_json

BASE = RetrievalProfile(expansion=True, weights=(.3, .7), evidence_policy="span-v3", infer_document_type=True)


def fixture(root):
    config, _ = read_json(root, Path("configs/indexing.yaml"))
    sources, document_hash, _ = load_development(root, config)
    chunks = build_chunks(sources, Strategy("article", 500, 50))
    manifest, _ = read_json(root, Path("evidence/indexing/index-manifest.json"))
    if document_hash != manifest["document_manifest_hash"] or digest_json(chunks) != manifest["chunk_manifest_hash"]:
        raise ValueError("Frozen corpus or chunk manifest changed")
    questions, dataset_hash = read_json(root, Path("data/evaluation/questions.v1.json"))
    frozen, _ = read_json(root, Path("evidence/indexing/development-set-manifest.json"))
    if dataset_hash != frozen["dataset_sha256"]:
        raise ValueError("Frozen development labels changed")
    return config, sources, chunks, document_hash, prepare_labels(questions, sources), dataset_hash


class MeasuredProvider:
    def __init__(self, provider):
        self.provider = provider
        self.spec = provider.spec
        self.embed_query = lru_cache(maxsize=256)(self._encode_query)
        self.query_ms = []
        self.corpus_ms = []

    def _encode_query(self, question):
        start = perf_counter()
        vector = self.provider.embed_query(question)
        self.query_ms.append((perf_counter() - start) * 1000)
        return vector

    def embed_documents(self, texts):
        start = perf_counter()
        vectors = self.provider.embed_documents(texts)
        self.corpus_ms.append((perf_counter() - start) * 1000)
        return vectors


def model_descriptor(root, name):
    data, checksum = read_json(root, Path(f"part-06.7-{name}.json"), 131072)
    return root / (checksum + "-snapshot"), data, checksum


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def active_rss_mib():
    with open("/proc/self/status") as proc:
        return next(int(row.split()[1]) / 1024 for row in proc if row.startswith("VmRSS:"))


class RecordedReranker:
    def __init__(self, model):
        self.spec = model.spec
        self.model = model
        self.cache = {}

    def score(self, query, candidates):
        key = query, candidates
        if key not in self.cache:
            if self.model is None:
                raise ValueError("Missing model scores for a changed candidate pool")
            self.cache[key] = self.model.score(query, candidates)
        return self.cache[key]


def run(root, model_root, name, reranking, chunking, *, rerank_leg=4, evidence_ablation=False, native_only=False):
    config, sources, chunks, document_hash, labels, dataset_hash = fixture(root)
    descriptor_sha = None
    model_disk = 0
    if name == "hash":
        base_provider = HashProvider(config["dimension"])
        before_rss = rss_mib()
        load_ms = 0
        validation = None
    else:
        import torch

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        snapshot, descriptor, descriptor_sha = model_descriptor(model_root, name)
        model_disk = sum(file.stat().st_size for file in snapshot.iterdir())
        before_rss = rss_mib()
        start = perf_counter()
        base_provider = LocalSafetensorProvider(snapshot, ModelSpec(**descriptor["spec"]), descriptor["files"],
                                                enabled=True)
        load_ms = (perf_counter() - start) * 1000
        input_texts = ("Arşiv başvurusu beş iş günü içinde yapılır.", "Sergi haftaya açılır.")
        vectors = base_provider.embed_documents(input_texts)
        query = base_provider.embed_query("Arşiv başvurusu için süre nedir?")
        empty = base_provider.embed_query(" ")
        try:
            base_provider.embed_query("başvuru " * 600)
        except ValueError:
            budget_rejected = True
        else:
            budget_rejected = False
        validation = {
            "tokenizer_class": type(base_provider.tokenizer).__name__, "is_fast": base_provider.tokenizer.is_fast,
            "padding_side": base_provider.tokenizer.padding_side, "query_norm": math.hypot(*query),
            "document_norms": [math.hypot(*vector) for vector in vectors],
            "finite": all(math.isfinite(x) for vector in (*vectors, query) for x in vector),
            "dimension": len(query), "empty_is_zero": not any(empty), "over_budget_rejected": budget_rejected,
            "ordered_batch_matches_single": vectors == tuple(base_provider.embed_documents((text,))[0]
                                                               for text in input_texts),
        }
        if not (validation["finite"] and validation["empty_is_zero"] and budget_rejected
                and validation["ordered_batch_matches_single"]
                and all(math.isclose(norm, 1, abs_tol=1e-5) for norm in
                        (validation["query_norm"], *validation["document_norms"]))):
            raise ValueError("Actual embedding runtime validation failed")
    after_load_rss = rss_mib()
    provider = MeasuredProvider(base_provider)
    settings = config | {"dimension": provider.spec.dimension, "dense_k": 50, "sparse_k": 50}

    def create_index(manifest):
        t = perf_counter()
        index = Index(manifest, document_hash, provider, settings, backend="faiss")
        return RetrievalEngine(index), (perf_counter() - t) * 1000, len(faiss.serialize_index(index.dense))

    engine, index_ms, index_bytes = create_index(chunks)
    if native_only:
        import numpy as np

        # Encode outside the timer. All vectors search the real frozen corpus
        # and the actual native index with the same dimension and model.
        vectors = [np.ascontiguousarray([provider.embed_query(item["question"])], dtype=np.float32)
                   for item, _ in labels]
        native = engine.index.dense
        for vector in vectors[:3]:
            native.search(vector, 4)
        times = []
        for vector in vectors:
            started = perf_counter()
            distances, positions = native.search(vector, 4)
            times.append((perf_counter() - started) * 1000)
            if positions.shape != (1, 4) or not np.isfinite(distances).all():
                raise ValueError("Invalid native FAISS result")
        return {
            "model": asdict(provider.spec), "faiss_version": engine.index.manifest["faiss_version"],
            "dataset_sha256": dataset_hash, "chunk_sha256": digest_json(chunks),
            "index_rows": native.ntotal, "index_type": type(native).__name__,
            "index_serialized_bytes": index_bytes, "native_faiss_only_ms": summary(times),
            "cpu_threads": 2, "warmup_queries": 3, "top_k": 4
        }
    profiles = {"hybrid_span_v3": _profile(engine, labels, BASE, {})}
    for key, weights in (("dense_weighted", (.7, .3)), ("equal_weights", (.5, .5))):
        profiles[key] = _profile(engine, labels, replace(BASE, weights=weights), {})
    profiles["pool8"] = _profile(engine, labels, replace(BASE, dense_k=8, sparse_k=8), {})
    extra = {}
    if chunking:
        tokenizer = ModelOffsets(base_provider)
        for strategy in (Strategy("token", 64, 16), Strategy("parent-child", 64, 16)):
            manifest = build_chunks(sources, strategy, tokenizer)
            for row in manifest["chunks"]:
                count = len(tokenizer.offsets(row["text"]))
                if count > tokenizer.budget:
                    raise ValueError("Actual tokenizer count exceeds model window")
            variant, time_ms, size = create_index(manifest)
            extra[strategy.name] = {
                "configuration": asdict(strategy), "tokenizer": manifest["tokenizer"],
                "chunk_hash": digest_json(manifest), "chunks": len(manifest["chunks"]), "parents": len(manifest["parents"]),
                "max_retokens": max(len(tokenizer.offsets(row["text"])) for row in manifest["chunks"]),
                "index_ms": time_ms, "index_bytes": size,
                "result": _profile(variant, labels, BASE, {}),
            }
    if reranking:
        wide = replace(BASE, dense_k=rerank_leg, sparse_k=rerank_leg, rerank_k=min(2 * rerank_leg, 17))
        if name != "hash":
            # Every dense query in this ablation is already encoded in the matched baseline.
            del base_provider
            provider.provider = None
            collect()
        for mode in ("dense", "bm25", "hybrid"):
            profiles[f"h01_{mode}"] = _profile(engine, labels, replace(wide, mode=mode), {})
        before_rerank = active_rss_mib()
        snapshot, descriptor, rerank_sha = model_descriptor(model_root, "bge-reranker")
        model = LocalBGEReranker(snapshot, descriptor, enabled=True)
        control = profiles["h01_hybrid"]
        active = replace(wide, rerank_mode="PRETRAINED_MODEL")
        cached = RecordedReranker(model)
        real = _profile(engine, labels, active, {}, cached)
        pairs = [(entry["id"], entry["counts"]["reranked"]) for name in ("ranked", "abstention")
                 for entry in real["queries"][name]]
        comparable = all(set(a["candidate_ids"]) == set(b["candidate_ids"])
                         for key in ("ranked", "abstention")
                         for a, b in zip(real["queries"][key], control["queries"][key], strict=True))
        policy, _ = read_json(root, Path("configs/reranking.yaml"))
        limits = policy["gain_cost"]
        gain = {metric: real["ranking_metrics"]["4"][metric] - control["ranking_metrics"]["4"][metric]
                for metric in ("recall", "mrr", "ndcg")}
        added = real["remaining_queries_ms"]["total_ms"]["median"] - control["remaining_queries_ms"]["total_ms"]["median"]
        ram = max(0, rss_mib() - before_rerank)
        successful = {entry["reranker_status"] for key in ("ranked", "abstention") for entry in real["queries"][key]
                      if entry["counts"]["unique_pool"]}
        actual = comparable and bool(sum(count for _, count in pairs)) and successful == {"APPLIED"}
        profiles["h01_hybrid_reranked"] = real
        extra["reranker"] = {
            "leg_limit": rerank_leg, "rerank_limit": active.rerank_k,
            "status": "PASS" if actual else "FAIL", "model": asdict(model.spec), "descriptor_sha256": rerank_sha,
            "runtime": model.runtime, "model_load_ms": model.loading_ms, "model_disk_bytes": model.weight_bytes,
            "scored_pairs": sum(count for _, count in pairs), "pairs_per_query": dict(pairs),
            "identical_candidate_sets": comparable, "nonempty_pool_statuses": sorted(successful),
            "gains_at_4": gain, "added_median_ms": added, "incremental_peak_rss_upper_bound_mib": ram,
            "policy": limits, "select_default": actual and gain["mrr"] >= limits["minimum_mrr4_gain"]
            and gain["ndcg"] >= limits["minimum_ndcg4_gain"] and -gain["recall"] <= limits["maximum_recall4_loss"]
            and added <= limits["maximum_added_median_ms"] and ram <= limits["maximum_peak_incremental_ram_mib"],
        }
        if evidence_ablation:
            from evaluate_part_06_8_evidence import evaluate, nli_smoke
            from rag_chatbot.semantic_evidence import SEMANTIC, SemanticPolicy

            if not actual:
                extra["model_evidence_ablation"] = {"status": "BLOCKED", "reason": "Incomplete reranker scoring"}
            else:
                cached.model = None
                del model
                collect()
                verifier, runtime = nli_smoke(model_root, configure_threads=False)
                verifier.score = lru_cache(maxsize=4096)(verifier.score)
                semantic = replace(wide, evidence_policy=SEMANTIC)
                strict = replace(semantic, semantic_policy=SemanticPolicy(require_nli=True))
                rows = [(item, targets, targets) for item, targets in labels]
                extra["model_evidence_ablation"] = {
                    "status": "PASS", "nli_runtime": runtime, "cached_reranker_query_pools": len(cached.cache),
                    "settings": asdict(strict),
                    "D_structural": evaluate(engine, rows, semantic),
                    "E_nli": evaluate(engine, rows, strict, verifier=verifier),
                    "F_nli_and_reranker": evaluate(engine, rows, replace(strict, rerank_mode="PRETRAINED_MODEL"),
                                                   verifier=verifier, reranker=cached),
                }
    return {
        "status": "PASS", "embedding": asdict(provider.spec), "descriptor_sha256": descriptor_sha,
        "execution": {"device": "cpu", "threads": 2, "backend": "FAISS", "query_cache": "in-process LRU after first encoding"},
        "dataset_sha256": dataset_hash, "document_manifest_sha256": document_hash,
        "chunk_manifest_sha256": digest_json(chunks), "validation": validation,
        "sources": len(sources), "chunks": len(chunks["chunks"]), "questions": len(labels),
        "load_ms_including_verification": load_ms, "model_disk_bytes": model_disk,
        "query_encoding_ms": summary(provider.query_ms), "corpus_encoding_ms": provider.corpus_ms[0],
        "index_build_including_encoding_ms": index_ms, "index_serialized_bytes": index_bytes,
        "peak_rss_mib": rss_mib(), "load_peak_rss_delta_mib": max(0, after_load_rss - before_rss),
        "profiles": profiles, "additional_experiments": extra,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("hash", "bert", "qwen"))
    parser.add_argument("--model-root", type=Path, default=Path(".rag-models"))
    parser.add_argument("--reranking", action="store_true")
    parser.add_argument("--chunking", action="store_true")
    parser.add_argument("--rerank-leg", type=int, choices=(4, 17), default=4)
    parser.add_argument("--evidence-ablation", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    if args.model == "hash" and (args.reranking or args.chunking):
        parser.error("Actual reranking and tokenizer experiments require a pretrained embedding")
    if args.evidence_ablation and not args.reranking:
        parser.error("Evidence ablation requires a reranker experiment")
    faiss.omp_set_num_threads(2)
    print(json.dumps(run(Path.cwd(), args.model_root.resolve(), args.model, args.reranking, args.chunking,
                         rerank_leg=args.rerank_leg, evidence_ablation=args.evidence_ablation, native_only=args.native_only),
                     indent=2, allow_nan=False))
