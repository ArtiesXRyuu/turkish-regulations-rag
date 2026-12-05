#!/usr/bin/env python3
"""Run bounded, matched offline inference on a frozen synthetic benchmark."""

import argparse
import contextlib
import dataclasses
import json
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from build_part_10_dataset import AS_OF, load, parsed, project, sha256, validate
from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.document_input import assert_plain
from rag_chatbot.embedding_providers import LocalSafetensorProvider, ModelOffsets, ModelSpec
from rag_chatbot.grounded.local_model import LocalGeneration
from rag_chatbot.grounded.pipeline import GroundedQA
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.index_lifecycle import EXCLUDED_STATUSES, Index
from rag_chatbot.model_worker import ModelWorker
from rag_chatbot.reranking import LocalBGEReranker
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile, candidates
from rag_chatbot.schemas import Chunk, content_digest
from rag_chatbot.synthetic import digest_json

THREADS = 2
MODEL_WAIT = 120
LOCKED_FILES = (
    "scripts/benchmark_part_10.py", "scripts/build_part_10_dataset.py", "scripts/report_part_10.py",
    "src/rag_chatbot/evaluation/metrics.py", "configs/generation-part-07.yaml",
    "src/rag_chatbot/advanced_chunks.py",
)
WARMUP = ("Başvuru için hangi birim yetkilidir?", "Belge ne zaman hazırlanır?", "İtiraz için süre nedir?")


def digest(path):
    return sha256(Path(path).read_bytes())


def git(*args):
    return subprocess.check_output(("git", *args), text=True).strip()


def new_file(path, row):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def frozen_inputs(root, split):
    """Read the source registry and question text, without opening any rubric."""
    manifest = load(root / "manifest.json")
    files = manifest["files"]
    def checked(name):
        if digest(root / name) != files[name]:
            raise ValueError(f"Input bytes changed: {name}")
        return load(root / name)
    registry = [r for r in checked("registry.json") if r["split"] == split]
    questions = checked(f"{split}-questions.json")
    if len(questions) != 60 or len({q["id"] for q in questions}) != 60:
        raise ValueError("Invalid question partition")
    start = perf_counter()
    sources = [(row, parsed(root, row)) for row in registry if row["status"] not in EXCLUDED_STATUSES]
    if any(sha256(project(blocks)[0].encode()) != row["projection_sha256"] for row, blocks in sources):
        raise ValueError("Corpus parser projection changed")
    parse_ms = (perf_counter() - start) * 1000
    return questions, sources, digest(root / "manifest.json"), parse_ms


def rss():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def live_rss(pid):
    lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    return next(int(line.split()[1]) / 1024 for line in lines if line.startswith("VmRSS:"))


def model_descriptor(root, name):
    descriptor, checksum = read_json(root, Path(f"part-06.7-{name}.json"), 131072)
    return root / f"{checksum}-snapshot", descriptor, checksum


class MeasuredProvider:
    def __init__(self, model, headings=None):
        self.model = model
        self.spec = model.spec
        self.headings = headings
        self.query_ms = []
        self.corpus_ms = []
        self.embed_query = lru_cache(maxsize=64)(self.encode_query)

    def encode_query(self, text):
        started = perf_counter()
        vector = self.model.embed_query(text)
        self.query_ms.append((perf_counter() - started) * 1000)
        return vector

    def embed_documents(self, texts):
        if self.headings is not None:
            texts = tuple(header + text for header, text in zip(self.headings, texts, strict=True))
        started = perf_counter()
        vectors = self.model.embed_documents(texts)
        self.corpus_ms.append((perf_counter() - started) * 1000)
        return vectors


def heading(row):
    return f"{row['document_type']} - {Path(row['source_path']).name}\n"


class HistoricalIndex(Index):
    @staticmethod
    def _sparse_rows(rows):
        return tuple(Chunk(row["chunk_id"], row["document_id"], text, content_digest(text))
                     for row in rows for text in [heading(row) + row["text"]])


class ObservedEngine(RetrievalEngine):
    def __init__(self, index, reranker):
        super().__init__(index)
        self.reranker = reranker
        self.last = None

    def retrieve(self, original, profile, **kwargs):
        self.last = super().retrieve(original, profile, reranker=self.reranker, **kwargs)
        return self.last


class ObservedWorker:
    """Capture only model inputs/outputs from this synthetic experiment."""

    def __init__(self, worker):
        self.worker = worker
        self.cache = {}
        self.last = None

    def score(self, question, count, units):
        key = digest_json([question, count, units])
        self.last = {"request_sha256": key, "prompt_units": units, "reused_generation": key in self.cache}
        if key in self.cache:
            text, timings = self.cache[key]
            return text, timings | {"reused_generation": True}
        text, timings = self.worker.score(question, count, units)
        self.last["raw_candidate"] = text
        self.cache[key] = text, timings
        return text, timings


class ObservedReranker:
    def __init__(self, worker=None, *, records=None, model_identity=None):
        self.worker = worker
        self.records = records
        self.model_identity = model_identity
        self.last = None
        self.spec = worker.spec if worker else None

    def score(self, query, candidates):
        key = digest_json([self.model_identity, query, candidates])
        if self.records is None:
            scores = self.worker.score(query, candidates)
        else:
            scores = self.records[key]
        self.last = {"request_sha256": key, "scores": scores, "reused_scores": self.records is not None}
        return scores


def reusable_reranking(path, split, config_hash, dataset_hash, model_hash, freeze_hash, name):
    with path.open(encoding="utf-8") as stream:
        identity = json.loads(stream.readline())
        rows = [json.loads(line) for line in stream]
    if (identity["phase"], identity["profile"], identity["split"], identity["config_sha256"],
            identity["dataset_sha256"], identity["freeze_sha256"]) != (
            "retrieval", name, split, config_hash, dataset_hash, freeze_hash):
        raise ValueError("Reranker source results differ from the frozen inference identity")
    if (len(rows) != 60 or len({row["id"] for row in rows}) != 60
            or any(row["retrieval"]["rerank_status"] != "APPLIED"
                   or row["reranker_replay"]["model_sha256"] != model_hash for row in rows)):
        raise ValueError("Reranker replay requires a complete successful comparison")
    from rag_chatbot.reranking import RerankerSpec

    table = {row["reranker_replay"]["request_sha256"]: row["reranker_replay"]["scores"] for row in rows}
    observer = ObservedReranker(records=table, model_identity=model_hash)
    observer.spec = RerankerSpec(**rows[0]["reranker_replay"]["spec"])
    if not all(row["reranker_replay"]["spec"] == dataclasses.asdict(observer.spec) for row in rows):
        raise ValueError("Reranker replay specification differs")
    return observer


def release_unloaded_model_pages(root):
    # The previous stage can leave large clean model files charged to this
    # cgroup. Release only pages for dedicated local model files we do not
    # plan to load into the generator. Its mandatory headroom gate stays active.
    for name in ("qwen", "bge-reranker"):
        if not (root / f"part-06.7-{name}.json").is_file():
            continue
        snapshot, _, _ = model_descriptor(root, name)
        assert_plain(snapshot)
        weights = snapshot / "model.safetensors"
        assert_plain(weights)
        with weights.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def index_model(name, root):
    snapshot, descriptor, checksum = model_descriptor(root, name)
    start = perf_counter()
    provider = LocalSafetensorProvider(snapshot, ModelSpec(**descriptor["spec"]), descriptor["files"], enabled=True)
    return provider, {"model": dataclasses.asdict(provider.spec), "descriptor_sha256": checksum,
                      "load_ms": (perf_counter() - start) * 1000, "rss_after_load_mib": rss()}


def create_index(sources, source_hash, model, config):
    chunk = config["chunk"]
    strategy = Strategy(chunk, 64, 16) if chunk in {"token", "parent-child"} else Strategy(chunk, 500, 50)
    start = perf_counter()
    manifest = build_chunks(sources, strategy, ModelOffsets(model) if chunk in {"token", "parent-child"} else None)
    chunk_ms = (perf_counter() - start) * 1000
    historical = config.get("heading_prefix", False)
    provider = MeasuredProvider(model, [heading(row) for row in manifest["chunks"]] if historical else None)
    _config = load(Path("configs/indexing.yaml")) | {"dimension": provider.spec.dimension,
               "dense_k": 20, "sparse_k": 20}
    start = perf_counter()
    index = (HistoricalIndex if historical else Index)(manifest, source_hash, provider, _config, backend="faiss")
    return index, manifest, (perf_counter() - start) * 1000, chunk_ms


def policy(config):
    historical = config.get("heading_prefix", False)
    rerank = "PRETRAINED_MODEL" if config.get("rerank") else "DISABLED"
    return RetrievalProfile(mode=config["mode"], weights=tuple(config["weights"]), dense_k=config["depth"],
                            sparse_k=config["depth"], rerank_mode=rerank, rerank_k=12, final_k=6,
                            expansion=not historical, query_profile="original" if historical else "normalized",
                            evidence_policy="span-v3", context_chars=3000)


def allowed(record, row_ids):
    for row in record.get("pool", ()):
        if row["chunk_id"] not in row_ids:
            raise ValueError("Retrieval yielded an ineligible candidate")


def compact(record):
    fields = ("chunk_id", "document_id", "document_version_id", "source_path", "source_span",
              "article", "page", "rank", "dense_rank", "sparse_rank", "fusion_rank", "reranker_score")
    return {
        "pool": [{key: row[key] for key in fields} for row in record["pool"][:10]],
        "candidate_count": record["counts"]["unique_pool"], "pre_rerank_ids": record["pre_rerank_ids"],
        "selected_ids": record["selected_ids"], "selected_pool": [
            {key: row[key] for key in fields} for row in record["pool"]
            if row["chunk_id"] in record["selected_ids"]],
        "delivered_spans": [{"document_version_id": row["document_version_id"], "source_span": span["source_span"]}
                            for row in record["evidence"] for span in row.get("support_spans", ())],
        "timings_ms": record["latency_ms"], "rerank_status": record["reranker_status"],
        "reason": record["abstention_reason"], "eligible_count": record["counts"]["eligible"],
    }


def previous_cases(path, identity, resume):
    if not path.exists():
        if resume:
            raise ValueError("No interrupted experiment found")
        return set()
    if not resume:
        raise ValueError("Result exists. Use explicit resume for missing cases")
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        new_file(path.with_suffix(".interrupted-tail.json"), {"preserved_hex": raw.rsplit(b"\n", 1)[-1].hex()})
        raw = raw[:raw.rfind(b"\n") + 1]
        path.write_bytes(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    if not rows or rows[0] != identity or len({r["id"] for r in rows[1:]}) != len(rows) - 1:
        raise ValueError("Resume identity or row invariants differ")
    return {r["id"] for r in rows[1:]}


def run_profile(args, benchmark, name, model, model_details, sources, questions, manifest_digest,
                writer, reranker, generation_worker, deadline, parse_ms, indexes):
    import faiss
    import numpy as np

    config = benchmark["profiles"][name]
    identity = {"profile": name, "phase": args.phase, "split": args.split, "config_sha256": digest(args.config),
                "dataset_sha256": manifest_digest, "model_sha256": model_details["descriptor_sha256"],
                "freeze_sha256": digest(args.freeze) if args.freeze else None, "generation_path": benchmark["path"],
                "replayed_reranker_results_sha256": digest(args.rerank_reuse) if args.rerank_reuse else None}
    path = args.out / f"{args.split}-{args.phase}-{name}.jsonl"
    completed = previous_cases(path, identity, args.resume)
    if len(completed) == len(questions):
        return
    index_key = config["chunk"], config.get("heading_prefix", False)
    index_reused = index_key in indexes
    if not index_reused:
        indexes[index_key] = create_index(sources, manifest_digest, model, config)
    index, chunk_manifest, build_ms, chunk_ms = indexes[index_key]
    active_reranker = reranker if config.get("rerank") else None
    candidate_engine = ObservedEngine(index, active_reranker)
    index.provider.embed_query.cache_clear()
    chosen = policy(config)
    filters = {"effective_on": benchmark["as_of"]}
    row_ids = candidates(candidate_engine.index.rows, filters)
    qa = None
    if generation_worker:
        qa = GroundedQA(candidate_engine, chosen, Settings(**load(Path(benchmark["generation"]))),
                        "LOCAL_PRETRAINED", writer, as_of=benchmark["as_of"], path=benchmark["path"])
    chunk_summary = [{
        "chunk_id": row["chunk_id"], "source_span": row["source_span"],
        "document_version_id": row["document_version_id"], "chars": len(row["text"]),
        "tokens": len(model.tokenizer(row["text"], add_special_tokens=False)["input_ids"]),
        "location_count": len(row["locations"]),
        "article_count": len({x["article"] for x in row["locations"] if x["article"]}),
        "table_count": len({x["table_id"] for x in row["locations"] if x["table_id"]}),
        "has_reference": "maddede" in row["text"].lower() or "maddesine" in row["text"].lower(),
    } for row in candidate_engine.index.rows]
    before_warm = perf_counter()
    warm_policy = dataclasses.replace(chosen, rerank_mode="DISABLED")
    for question in WARMUP:
        RetrievalEngine.retrieve(candidate_engine, question, warm_policy, filters=filters)
    warm_ms = (perf_counter() - before_warm) * 1000
    provider = candidate_engine.index.provider
    native_samples, tokenize_samples = [], []
    if chosen.mode != "bm25":
        native = candidate_engine.index.dense
        for question in WARMUP:
            example = RetrievalEngine.retrieve(candidate_engine, question, warm_policy, filters=filters)["processed_query"]
            vector = np.ascontiguousarray([provider.embed_query(example)], dtype=np.float32)
            started = perf_counter()
            native.search(vector, min(10, native.ntotal))
            native_samples.append((perf_counter() - started) * 1000)
            started = perf_counter()
            model.tokenizer(model.spec.query_instruction + example, add_special_tokens=True, truncation=False,
                            return_tensors="pt")
            tokenize_samples.append((perf_counter() - started) * 1000)
    provider.query_ms.clear()
    total_start = perf_counter()
    mode = "a" if completed or args.resume else "x"
    with path.open(mode, encoding="utf-8") as output:
        if mode == "x":
            output.write(json.dumps(identity) + "\n")
            output.flush()
        for item in questions:
            if item["id"] in completed:
                continue
            if perf_counter() >= deadline:
                raise TimeoutError("Configured benchmark execution budget exhausted")
            question = item["question"]
            candidate_engine.last = None
            if active_reranker:
                active_reranker.last = None
            if qa:
                writer.last = None
                value = qa.answer(question, trace_context=True)
                value["prompt_observation"] = writer.last
                value["rss_mib"] = live_rss(generation_worker.process.pid) if not generation_worker.dead else None
                result = {"id": item["id"], "generation": value}
            else:
                candidate_engine.retrieve(question, chosen, filters=filters)
                result = {"id": item["id"]}
            record = candidate_engine.last
            if record:
                allowed(record, row_ids)
            result["retrieval"] = compact(record) if record else None
            if active_reranker and active_reranker.last:
                result["reranker_replay"] = active_reranker.last | {
                    "model_sha256": active_reranker.model_identity, "spec": dataclasses.asdict(active_reranker.spec)}
            output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
    sample_query = model.embed_query(WARMUP[0])
    norms = [math.hypot(*vector) for vector in candidate_engine.index.vectors]
    resources = {
        "identity": identity, "resume_session": bool(args.resume), "profile": dataclasses.asdict(chosen),
        "model": model_details, "document_parsing_ms": parse_ms, "index_reused": index_reused,
        "chunk_construction_ms": None if index_reused else chunk_ms,
        "index_construction_ms": None if index_reused else build_ms, "isolated_native_search_ms": native_samples,
        "isolated_query_tokenization_ms": tokenize_samples,
        "index_bytes": len(faiss.serialize_index(candidate_engine.index.dense)), "query_encode_ms": provider.query_ms,
        "document_encode_ms": [] if index_reused else provider.corpus_ms, "warmup_searches": len(WARMUP), "warmup_retrieval_ms": warm_ms,
        "fresh_requests": len(questions) - len(completed), "profile_total_ms": (perf_counter() - total_start) * 1000,
        "query_norm": math.hypot(*sample_query), "document_norm_range": [min(norms), max(norms)],
        "native_index": "IndexFlatIP", "faiss_version": faiss.__version__, "rss_high_water_mib": rss(),
        "chunk_sha256": digest_json(chunk_manifest), "tokenizer": chunk_manifest["tokenizer"],
        "chunk_summary": chunk_summary, "parents": len(chunk_manifest["parents"]),
        "reranker_model_load_ms": active_reranker.worker.loading_ms if active_reranker and active_reranker.worker else None,
        "reranker_weight_bytes": active_reranker.worker.weight_bytes if active_reranker and active_reranker.worker else None,
        "reranker_worker_rss_mib": (live_rss(active_reranker.worker.process.pid)
                                    if active_reranker and active_reranker.worker and not active_reranker.worker.dead else None),
        "reranker_reuse_file_sha256": digest(args.rerank_reuse) if args.rerank_reuse else None,
        "generator_initialization_ms": generation_worker.loading_ms if generation_worker else None,
        "generator_runtime": generation_worker.runtime if generation_worker else None,
        "generator_warmup_ms": generation_worker.benchmark_warmup_ms if generation_worker else None,
        "generator_network_denied": generation_worker.network_denied if generation_worker else None,
    }
    suffix = f".resume-{len(completed)}" if args.resume else ""
    new_file(path.with_suffix(f"{suffix}.resources.json"), resources)
    print(f"{args.split} {args.phase} {name}: {len(questions)} completed", flush=True)


def check_frozen(args, config):
    if args.split != "locked-test":
        if args.freeze:
            raise ValueError("Development commands reject a locked-test permit")
        return
    if not args.freeze:
        raise ValueError("Locked inference requires an explicit freeze identity")
    freeze = load(args.freeze)
    if freeze["config_sha256"] != digest(args.config) or freeze["dataset_sha256"] != digest(args.dataset / "manifest.json"):
        raise ValueError("Frozen config or dataset differs")
    if args.phase not in freeze["allowed"] or not set(args.profiles) <= set(freeze["allowed"][args.phase]):
        raise ValueError("Unfrozen comparison")
    if "recommended" not in config or freeze["implementation_commit"] != git("rev-parse", "HEAD"):
        raise ValueError("Locked inference must execute from its final implementation commit")
    if any(digest(path) != expected for path, expected in freeze["code_sha256"].items()):
        raise ValueError("Frozen evaluation code differs")
    for path, expected in freeze["model_descriptor_sha256"].items():
        if digest(args.model_root / path) != expected:
            raise ValueError("Frozen model descriptor differs")


def freeze_config(args):
    config = load(args.config)
    if "recommended" not in config or not args.generation_profiles:
        raise ValueError("Freeze requires a declared recommended profile and generation comparisons")
    if set(args.generation_profiles) - config["profiles"].keys():
        raise ValueError("Unknown generation profile")
    scopes = ("src", "scripts", "configs", args.dataset.as_posix())
    if git("status", "--porcelain", "--", *scopes):
        raise ValueError("Commit the implementation and dataset before the final freeze")
    files = set(LOCKED_FILES)
    files.update(str(p) for p in Path("src/rag_chatbot").rglob("*.py"))
    model_files = ["part-06.7-bert.json", "part-06.7-qwen.json", "part-06.7-bge-reranker.json",
                   "part-07-qwen3-instruct.json"]
    new_file(args.freeze, {"implementation_commit": git("rev-parse", "HEAD"),
                           "dataset_sha256": digest(args.dataset / "manifest.json"),
                           "config_sha256": digest(args.config), "code_sha256": {p: digest(p) for p in sorted(files)},
                           "model_descriptor_sha256": {p: digest(args.model_root / p) for p in model_files},
                           "allowed": {"retrieval": list(config["profiles"]), "generation": args.generation_profiles}})


def infer(args):
    import faiss
    import torch

    config = load(args.config)
    if args.split not in ("development", "locked-test") or not args.profiles or not args.phase:
        raise ValueError("Inference requires explicit split, phase and profiles")
    check_frozen(args, config)
    if config["threads"] != THREADS or config["as_of"] != AS_OF:
        raise ValueError("Unknown execution constraints")
    selections = [config["profiles"][name] for name in args.profiles]
    models = {profile["embedding"] for profile in selections}
    if len(models) != 1:
        raise ValueError("Use separate bounded processes for different embedding models")
    args.out.mkdir(parents=True, exist_ok=True)
    questions, sources, manifest, parse_ms = frozen_inputs(args.dataset, args.split)
    deadline = perf_counter() + min(config["per_experiment_seconds"], args.seconds)
    faiss.omp_set_num_threads(THREADS)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    with contextlib.ExitStack() as stack:
        reranker = None
        if args.rerank_reuse and (args.phase != "generation" or len(args.profiles) != 1 or not selections[0].get("rerank")):
            raise ValueError("Reranker replay is for a single reranked generation profile")
        if any(profile.get("rerank") for profile in selections):
            snapshot, descriptor, checksum = model_descriptor(args.model_root, "bge-reranker")
            if args.rerank_reuse:
                reranker = reusable_reranking(args.rerank_reuse, args.split, digest(args.config), manifest, checksum,
                                              digest(args.freeze) if args.freeze else None, args.profiles[0])
            else:
                worker = stack.enter_context(ModelWorker(LocalBGEReranker, snapshot, descriptor,
                                                         load_timeout=MODEL_WAIT, network_denied=True))
                reranker = ObservedReranker(worker, model_identity=checksum)
        generator = None
        if args.phase == "generation":
            if not reranker or reranker.records is not None:
                release_unloaded_model_pages(args.model_root)
            settings = Settings(**load(Path(config["generation"])))
            descriptor, checksum = read_json(args.model_root, Path(settings.model), 131072)
            generator = stack.enter_context(ModelWorker(
                LocalGeneration, args.model_root / f"{checksum}-snapshot", descriptor, settings,
                load_timeout=settings.load_seconds, network_denied=True))
            warm_started = perf_counter()
            generator.score("Deneme başvurusu kaç gün içinde yapılır?", 1, [{
                "id": "E1", "text": "Deneme başvurusu dört iş günü içinde yapılır.", "scope": [],
                "article": None, "clause": None, "evidence": "verified",
            }])
            generator.benchmark_warmup_ms = (perf_counter() - warm_started) * 1000
        writer = ObservedWorker(generator) if generator else None
        model, identity = index_model(models.pop(), args.model_root)
        indexes = {}
        for name in args.profiles:
            run_profile(args, config, name, model, identity, sources, questions, manifest, writer, reranker,
                        generator, deadline, parse_ms, indexes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "infer", "freeze"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("development", "locked-test"))
    parser.add_argument("--phase", choices=("retrieval", "generation"))
    parser.add_argument("--profiles", nargs="+")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--generation-profiles", nargs="+")
    parser.add_argument("--rerank-reuse", type=Path)
    parser.add_argument("--model-root", type=Path, default=Path(".rag-models"))
    parser.add_argument("--seconds", type=int, choices=range(1, 901), metavar="1..900", default=900)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "validate":
        print({split: {"questions": len(q), "documents": len(r)}
               for split, (q, _, r) in validate(args.dataset).items()})
    elif not args.config:
        parser.error("This command requires --config")
    elif args.command == "freeze":
        if not args.freeze:
            parser.error("Freeze requires --freeze")
        freeze_config(args)
    else:
        if not args.out:
            parser.error("Inference requires --out")
        for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                           "OMP_NUM_THREADS": str(THREADS), "OPENBLAS_NUM_THREADS": str(THREADS)}.items():
            os.environ[key] = value
        infer(args)


if __name__ == "__main__":
    main()
