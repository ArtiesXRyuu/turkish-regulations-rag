"""Explicit Part 05 commands, separate from the frozen baseline CLI."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

from .advanced_chunks import Strategy, build_chunks, expand_parents
from .development_eval import evaluate, prepare_labels
from .document_input import checked_root
from .embedding_providers import HashProvider, LocalSafetensorProvider, ModelOffsets, ModelSpec
from .index_lifecycle import Index, VectorCache, activate, changes, validate_index
from .indexing_corpus import load_development, read_json
from .synthetic import digest_json

CHUNK_CONFIG = Path("configs/chunking.yaml")
INDEX_CONFIG = Path("configs/indexing.yaml")
EVALUATION = Path("data/evaluation/questions.v1.json")
COMMANDS = {"build-chunks", "build-vector-index", "validate-index", "index-changes", "validate-cache",
            "query-index", "evaluate-embeddings"}


def register(commands):
    for name in sorted(COMMANDS):
        command = commands.add_parser(name, help="run the approved synthetic indexing profile")
        command.add_argument("--config", type=Path, default=INDEX_CONFIG)
        command.add_argument("--chunk-config", type=Path, default=CHUNK_CONFIG)
        command.add_argument("--strategy", choices=("article", "token", "parent-child"), default="article")
        command.add_argument("--token-size", type=int, choices=(64, 256, 384, 512), default=256)
        command.add_argument("--backend", choices=("python-test-double", "faiss"), default="python-test-double")
        if name in {"validate-index", "index-changes"}:
            command.add_argument("--manifest", type=Path, required=True)
        if name in {"build-vector-index", "validate-cache"}:
            command.add_argument("--cache", action="store_true")
        if name == "build-vector-index":
            command.add_argument("--activate", action="store_true")
        if name == "query-index":
            command.add_argument("--question", required=True)
            command.add_argument("--filter", action="append", default=[])
            command.add_argument("--method", choices=("dense", "sparse", "hybrid"), default="hybrid")
            command.add_argument("--parent-budget", type=int, default=0)
        if name == "evaluate-embeddings":
            command.add_argument("--model-spec", help="approved descriptor filename within .rag-models")
            command.add_argument("--model-tokenizer", action="store_true",
                                 help="use verified local model offsets in token profiles")
            command.add_argument("--evaluation-config", type=Path, default=Path("configs/embedding-evaluation.yaml"))


def _strategy(settings, name, size=256):
    if settings.get("version") != "chunking-v1":
        raise ValueError("Unsupported chunk configuration")
    if name == "article":
        profile = settings["article"]
    elif name == "token":
        matches = [profile for profile in settings["token_profiles"] if profile["size"] == size]
        if len(matches) != 1:
            raise ValueError("Unsupported or duplicate token size")
        profile = matches[0]
    else:
        profile = settings["child"]
    return Strategy(name, **profile, version=settings["version"])


def _owned_directory(root, name):
    path = root / name
    path.mkdir(exist_ok=True)
    return checked_root(path)


def _build(sources, cfg, doc_hash, strategy, provider, backend, cache=None, tokenizer=None):
    chunks = build_chunks(sources, strategy, tokenizer)
    start = perf_counter()
    index = Index(chunks, doc_hash, provider, cfg, backend=backend, cache=cache)
    return chunks, index, 1000 * (perf_counter() - start)


def run(args):
    from dataclasses import asdict

    root = checked_root(Path.cwd())
    settings, _ = read_json(root, args.chunk_config)
    cfg, _ = read_json(root, args.config)
    if cfg.get("version") != "indexing-v1":
        raise ValueError("Unsupported index configuration")
    sources, doc_hash, excluded = load_development(root, cfg)
    strategy = _strategy(settings, args.strategy, args.token_size)
    if args.command == "build-chunks":
        return build_chunks(sources, strategy)
    provider = HashProvider(cfg["dimension"])
    if args.command == "evaluate-embeddings":
        plan, plan_sha = read_json(root, args.evaluation_config)
        cutoffs = plan["cutoffs"]
        if (plan["version"] != "embedding-evaluation-v1" or plan["dataset"] != "turkish-development-v1"
                or cutoffs != sorted(set(cutoffs)) or not cutoffs or any(type(k) is not int or not 1 <= k <= 8 for k in cutoffs)):
            raise ValueError("Invalid evaluation configuration")
        dataset, dataset_sha = read_json(root, EVALUATION)
        labels = prepare_labels(dataset, sources)
        tokenizer = None
        if args.model_tokenizer and not args.model_spec:
            raise ValueError("A local model is required for model tokenization")
        if args.model_spec:
            model_root = checked_root(root / ".rag-models")
            if Path(args.model_spec).name != args.model_spec or not args.model_spec.endswith(".json"):
                raise ValueError("Expected a local model descriptor filename")
            descriptor, descriptor_sha = read_json(model_root, Path(args.model_spec), 131072)
            spec = ModelSpec(**descriptor["spec"])
            cfg = {**cfg, "dimension": spec.dimension}
            snapshot = checked_root(model_root / (descriptor_sha + "-snapshot"))
            provider = LocalSafetensorProvider(snapshot, spec, descriptor["files"], enabled=True)
            if args.model_tokenizer:
                tokenizer = ModelOffsets(provider)
        profiles = [_strategy(settings, "article"), *[
            _strategy(settings, "token", size) for size in (64, 256, 384, 512)],
            _strategy(settings, "parent-child")]
        results = []
        for profile in profiles:
            if tokenizer is not None and profile.name != "article" and profile.size > tokenizer.budget:
                results.append({"strategy": asdict(profile), "status": "NOT RUN",
                                "reason": "Profile exceeds model limit after special tokens"})
                continue
            chunks, index, elapsed = _build(sources, cfg, doc_hash, profile, provider, args.backend,
                                             tokenizer=tokenizer)
            results.append({"strategy": asdict(profile), "child_or_flat_count": len(chunks["chunks"]),
                            "parent_count": len(chunks["parents"]), "index_build_ms": elapsed,
                            "index_id": index.manifest["index_id"], "chunk_tokenizer": chunks["tokenizer"],
                            **evaluate(index, labels, cutoffs)})
        return {"dataset": dataset["version"], "dataset_sha256": dataset_sha, "evaluation_config_sha256": plan_sha,
                "document_manifest_hash": doc_hash, "source_count": len(sources), "part04_records_excluded": excluded,
                "sources": [{"path": row["source_path"], "sha256": row["sha256"]} for row, _ in sources],
                "provider": asdict(provider.spec), "backend": args.backend, "profiles": results}
    cache = (VectorCache(_owned_directory(root, ".rag-vector-cache"))
             if getattr(args, "cache", False) or args.command == "validate-cache" else None)
    chunks, index, elapsed = _build(sources, cfg, doc_hash, strategy, provider, args.backend, cache)
    if args.command in {"validate-index", "index-changes"}:
        old, _ = read_json(root, args.manifest)
        if args.command == "index-changes":
            return changes(old, index.manifest)
        validate_index(old, index.manifest)
        return {"status": "PASS", "index_id": index.manifest["index_id"]}
    if args.command == "validate-cache":
        second = VectorCache(cache.root)
        _, rebuilt, _ = _build(sources, cfg, doc_hash, strategy, provider, args.backend, second)
        validate_index(index.manifest, rebuilt.manifest)
        return {"status": "PASS", "first": {"hits": cache.hits, "misses": cache.misses, "rejected": cache.rejected},
                "second": {"hits": second.hits, "misses": second.misses, "rejected": second.rejected}}
    if args.command == "query-index":
        filters = dict(pair.split("=", 1) for pair in args.filter)
        hits = index.search(args.question, filters=filters, method=args.method)
        rows = [index.by_id[hit.chunk_id] for hit in hits]
        expanded = expand_parents(rows, chunks["parents"], args.parent_budget) if args.parent_budget else []
        return {"index_id": index.manifest["index_id"], "backend": index.manifest["dense_backend"],
                "hits": [asdict(hit) for hit in hits], "records": rows, "expanded": expanded}
    if args.activate:
        activate(_owned_directory(root, ".rag-index"), index)
    return index.manifest
