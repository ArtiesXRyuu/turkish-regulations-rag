#!/usr/bin/env python3
"""Evaluate the two evidence policies on the same approved synthetic index."""

import argparse
import json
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


def run(root, control=False, backend="faiss", *, profile_path=Path("configs/retrieval-remediation.yaml"),
        dataset_manifest=None):
    cfg, _ = read_json(root, Path("configs/indexing.yaml"))
    sources, document_hash, _ = load_development(root, cfg)
    chunks = build_chunks(sources, Strategy("article", 500, 50))
    frozen_index, _ = read_json(root, Path("evidence/indexing/index-manifest.json"))
    if (document_hash != frozen_index["document_manifest_hash"]
            or digest_json(chunks) != frozen_index["chunk_manifest_hash"]):
        raise ValueError("Frozen corpus or chunk identity changed")
    if dataset_manifest is not None:
        manifest, _ = read_json(root, dataset_manifest)
        dataset_path, expected = Path(manifest["dataset"]), manifest["sha256"]
    elif control:
        manifest, _ = read_json(root, Path("evidence/remediation/control-set-manifest.json"))
        dataset_path, expected = Path(manifest["dataset"]), manifest["sha256"]
    else:
        manifest, _ = read_json(root, Path("evidence/indexing/development-set-manifest.json"))
        dataset_path, expected = Path("data/evaluation/questions.v1.json"), manifest["dataset_sha256"]
    dataset, digest = read_json(root, dataset_path)
    if digest != expected:
        raise ValueError("Frozen dataset identity changed")

    labels = prepare_labels(dataset, sources)
    settings, config_hash = read_json(root, profile_path)
    for key in ("version", "device", "backend", "embedding_provider", "sparse_backend", "local_only"):
        del settings[key]
    filters = settings.pop("metadata_filters")
    settings["weights"] = tuple(settings["weights"])
    profile = RetrievalProfile(**settings)
    start = perf_counter()
    index = Index(chunks, document_hash, HashProvider(cfg["dimension"]), {**cfg, "dense_k": 50, "sparse_k": 50},
                  backend=backend)
    elapsed_ms = 1000 * (perf_counter() - start)
    engine = RetrievalEngine(index)
    return {
        "dataset_sha256": digest,
        "config_sha256": config_hash,
        "index_id": index.manifest["index_id"],
        "chunk_manifest_hash": index.manifest["chunk_manifest_hash"],
        "backend": index.manifest["dense_backend"],
        "embedding_provider": index.manifest["embedding_provider"],
        "source_count": len(sources),
        "chunk_count": len(chunks["chunks"]),
        "index_build_ms": elapsed_ms,
        "legacy": _profile(engine, labels, replace(profile, evidence_policy="legacy"), filters),
        "remediation": _profile(engine, labels, profile, filters),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true", help="Run the frozen additional control set")
    parser.add_argument("--backend", choices=("faiss", "python-test-double"), default="faiss")
    parser.add_argument("--profile-config", type=Path, default=Path("configs/retrieval-remediation.yaml"))
    parser.add_argument("--dataset-manifest", type=Path)
    args = parser.parse_args()
    if args.control and args.dataset_manifest:
        parser.error("--control and --dataset-manifest are mutually exclusive")
    print(json.dumps(run(Path.cwd(), args.control, args.backend, profile_path=args.profile_config,
                         dataset_manifest=args.dataset_manifest), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
