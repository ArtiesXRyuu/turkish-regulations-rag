"""Part 06 commands over the frozen article corpus."""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from .advanced_chunks import Strategy, build_chunks
from .development_eval import prepare_labels
from .document_input import checked_root
from .embedding_providers import HashProvider, LocalSafetensorProvider, ModelSpec
from .index_lifecycle import Index
from .indexing_corpus import load_development, read_json
from .model_worker import ModelWorker
from .reranking import LexicalReranker, LocalBGEReranker
from .retrieval_engine import RetrievalEngine, RetrievalProfile
from .retrieval_evaluation import experiments
from .semantic_evidence import SEMANTIC, SemanticPolicy
from .source_support import LocalNLI
from .synthetic import digest_json

COMMANDS = {"retrieve", "evaluate-retrieval", "compare-retrieval"}


def register(commands):
    for name in sorted(COMMANDS):
        command = commands.add_parser(name, help="retrieve evidence or compare offline retrieval profiles")
        command.add_argument("--config", type=Path, default=Path("configs/retrieval.yaml"))
        command.add_argument("--backend", choices=("faiss", "python-test-double"))
        command.add_argument("--embedding-descriptor", help="vetted embedding descriptor filename in .rag-models")
        command.add_argument("--reranker-descriptor", help="vetted JSON filename in .rag-models")
        if name == "retrieve":
            command.add_argument("--question", required=True)
            command.add_argument("--nli-descriptor", help="vetted NLI descriptor filename in .rag-models")
            command.add_argument("--mode", choices=("dense", "bm25", "hybrid"))
            command.add_argument("--expand", action="store_true")
            command.add_argument("--filter", action="append", default=[])
            command.add_argument("--reranker", choices=("DISABLED", "TEST_DOUBLE", "PRETRAINED_MODEL"))


def _snapshot(root, filename):
    if Path(filename).name != filename or not filename.endswith(".json"):
        raise ValueError("Expected a reviewed local model descriptor filename")
    folder = checked_root(root / ".rag-models")
    descriptor, checksum = read_json(folder, Path(filename), 131072)
    return folder / (checksum + "-snapshot"), descriptor


def run(args):
    with ExitStack() as workers:
        return _run(args, workers)


def prepare_engine(root, config, backend_override=None, embedding_descriptor=None):
    settings, config_hash = read_json(root, config)
    if (settings.pop("version") != "retrieval-v1" or settings.pop("device") != "cpu"
            or settings.pop("local_only") is not True
            or settings.pop("embedding_provider") != "HASH_TEST_DOUBLE"
            or settings.pop("sparse_backend") != "stdlib-bm25-positive-idf-v1"):
        raise ValueError("Unsupported retrieval configuration")
    backend = backend_override or settings["backend"]
    settings.pop("backend")
    filters = settings.pop("metadata_filters")
    if not isinstance(filters, dict):
        raise ValueError("Invalid metadata filters")
    settings["weights"] = tuple(settings["weights"])
    if "semantic_policy" in settings:
        settings["semantic_policy"] = SemanticPolicy(**settings["semantic_policy"])
    profile = RetrievalProfile(**settings)
    cfg, _ = read_json(root, Path("configs/indexing.yaml"))
    sources, doc_hash, _ = load_development(root, cfg)
    chunks = build_chunks(sources, Strategy("article", 500, 50))
    frozen, _ = read_json(root, Path("evidence/indexing/index-manifest.json"))
    if digest_json(chunks) != frozen["chunk_manifest_hash"] or doc_hash != frozen["document_manifest_hash"]:
        raise ValueError("Frozen Part 05 corpus or chunk identity changed")
    # Each leg requests its own cutoff. The index envelope must not truncate
    # the larger experimental candidate pools before their profiles do.
    if embedding_descriptor:
        snapshot, descriptor = _snapshot(root, embedding_descriptor)
        provider = LocalSafetensorProvider(snapshot, ModelSpec(**descriptor["spec"]), descriptor["files"], enabled=True)
    else:
        provider = HashProvider(cfg["dimension"])
    index = Index(chunks, doc_hash, provider,
                  cfg | {"dimension": provider.spec.dimension, "dense_k": 50, "sparse_k": 50}, backend=backend)
    return RetrievalEngine(index), profile, filters, sources, config_hash


def _run(args, workers):
    root = checked_root(Path.cwd())
    engine, profile, filters, sources, config_hash = prepare_engine(
        root, args.config, args.backend, args.embedding_descriptor,
    )
    index = engine.index
    real, load_status = None, None
    if args.reranker_descriptor:
        try:
            real = workers.enter_context(ModelWorker(LocalBGEReranker, *_snapshot(root, args.reranker_descriptor)))
        except (ImportError, OSError, ValueError, KeyError, RuntimeError):
            load_status = "BLOCKED_LOCAL_MODEL_OR_RUNTIME"
    if args.command == "retrieve":
        overrides = {"mode": args.mode or profile.mode, "expansion": profile.expansion or args.expand}
        overrides["rerank_mode"] = args.reranker or ("PRETRAINED_MODEL" if args.reranker_descriptor else profile.rerank_mode)
        profile = replace(profile, **overrides)
        for item in args.filter:
            key, value = item.split("=", 1)
            filters[key] = value
        reranker = LexicalReranker() if profile.rerank_mode == "TEST_DOUBLE" else (
            real if profile.rerank_mode == "PRETRAINED_MODEL" else None)
        verifier = None
        if args.nli_descriptor:
            if profile.evidence_policy != SEMANTIC:
                raise ValueError("An NLI descriptor requires the semantic evidence profile")
            profile = replace(profile, semantic_policy=replace(profile.semantic_policy, require_nli=True))
            try:
                verifier = workers.enter_context(ModelWorker(LocalNLI, *_snapshot(root, args.nli_descriptor)))
            except (ImportError, OSError, ValueError, RuntimeError):
                load_status = "BLOCKED_LOCAL_NLI_MODEL_OR_RUNTIME"
        return engine.retrieve(args.question, profile, filters=filters, reranker=reranker,
                               verifier=verifier) | {"model_load_status": load_status}

    dataset, sha = read_json(root, Path("data/evaluation/questions.v1.json"))
    fixed, _ = read_json(root, Path("evidence/indexing/development-set-manifest.json"))
    if sha != fixed["dataset_sha256"]:
        raise ValueError("Frozen question file changed")
    labels = prepare_labels(dataset, sources)
    policy, policy_hash = read_json(root, Path("configs/reranking.yaml"))
    if policy["enabled"] is not False or policy["device"] != "cpu" or policy["local_only"] is not True:
        raise ValueError("Reranking must default to disabled and local CPU")
    return {"retrieval_config_sha256": config_hash, "reranking_policy_sha256": policy_hash,
            "dataset_sha256": sha, "sources": len(sources), "chunks": len(index.rows),
            "question_count": len(labels), "filter_policy": filters,
            "dense_backend": index.manifest["dense_backend"], "embedding_provider": index.spec.provider,
            "model_load_status": load_status, **experiments(engine, labels, profile, filters, policy["gain_cost"], real)}
