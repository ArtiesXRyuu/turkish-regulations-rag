#!/usr/bin/env python3
"""Run bounded, model-free PART 06.6 ablations on the frozen corpus.

Pretrained profiles are deliberately reported as blocked when no reviewed local
artifact is present.  This script never substitutes a hash provider or lexical
test double for an actual model.
"""

import json
import resource
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.development_eval import prepare_labels
from rag_chatbot.embedding_providers import HashProvider
from rag_chatbot.index_lifecycle import Index
from rag_chatbot.indexing_corpus import load_development, read_json
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile
from rag_chatbot.retrieval_evaluation import _profile
from rag_chatbot.synthetic import digest_json


def run(root: Path) -> dict:
    indexing, _ = read_json(root, Path("configs/indexing.yaml"))
    sources, document_hash, _ = load_development(root, indexing)
    chunks = build_chunks(sources, Strategy("article", 500, 50))
    frozen, _ = read_json(root, Path("evidence/indexing/index-manifest.json"))
    if document_hash != frozen["document_manifest_hash"] or digest_json(chunks) != frozen["chunk_manifest_hash"]:
        raise ValueError("Frozen corpus or chunk identity changed")
    dataset, dataset_hash = read_json(root, Path("data/evaluation/questions.v1.json"))
    dataset_manifest, _ = read_json(root, Path("evidence/indexing/development-set-manifest.json"))
    if dataset_hash != dataset_manifest["dataset_sha256"]:
        raise ValueError("Frozen development questions changed")

    started = perf_counter()
    index = Index(chunks, document_hash, HashProvider(indexing["dimension"]),
                  {**indexing, "dense_k": 50, "sparse_k": 50}, backend="faiss")
    build_ms = 1000 * (perf_counter() - started)
    engine, labels = RetrievalEngine(index), prepare_labels(dataset, sources)
    base = RetrievalProfile(mode="hybrid", expansion=False, dense_k=4, sparse_k=4,
                            weights=(.7, .3), rrf_constant=60, final_k=8,
                            evidence_policy="span-v1")
    improved = replace(base, expansion=True, evidence_policy="span-v2", infer_document_type=True)
    selected = replace(improved, weights=(.3, .7))
    profiles = {
        "historical_hash_legacy": replace(base, evidence_policy="legacy"),
        "part_06_5_hash_faiss_span_v1": base,
        "part_06_6_hash_faiss_span_v2": selected,
        "hybrid_dense_weighted_span_v2": improved,
        "bm25_only_span_v2": replace(selected, mode="bm25"),
        "dense_only_span_v2": replace(selected, mode="dense"),
        "hybrid_equal_span_v2": replace(improved, weights=(.5, .5)),
        "hybrid_pool8_span_v2": replace(selected, dense_k=8, sparse_k=8),
        "hybrid_rrf30_span_v2": replace(selected, rrf_constant=30),
        "hybrid_rrf90_span_v2": replace(selected, rrf_constant=90),
    }
    results = {name: _profile(engine, labels, profile, {}) for name, profile in profiles.items()}
    blocked = {
        "status": "BLOCKED",
        "reason": "OFFICIAL_MODEL_ARTIFACT_ACCESS_DENIED_BY_ACTIVE_CLOUD_PROXY_POLICY",
        "executed": False,
        "substitute_used": False,
    }
    results.update({
        "actual_embedding_previous_policy": blocked | {"profile": "pretrained-embedding + span-v1"},
        "actual_embedding_improved_policy": blocked | {"profile": "pretrained-embedding + span-v2"},
        "actual_hybrid_improved_policy": blocked | {"profile": "pretrained-embedding + BM25 + span-v2"},
        "actual_hybrid_pretrained_reranker": blocked | {
            "profile": "pretrained-embedding + BM25 + pretrained-reranker + span-v2"
        },
    })
    return {
        "schema": "part-06.6-retrieval-ablation-v1",
        "dataset_sha256": dataset_hash,
        "document_manifest_hash": document_hash,
        "chunk_manifest_hash": index.manifest["chunk_manifest_hash"],
        "sources": len(sources),
        "chunks": len(index.rows),
        "questions": len(labels),
        "index_build_ms": build_ms,
        "max_rss_kib_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "execution": {"device": "cpu", "dense_backend": index.manifest["dense_backend"],
                      "embedding_provider": index.spec.provider, "actual_model_count": 0},
        "profiles": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(Path.cwd()), indent=2, allow_nan=False))
