"""Offline Turkish answer command."""

import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from ..document_input import checked_root
from ..indexing_corpus import read_json
from ..model_worker import ModelWorker
from ..retrieval_cli import _snapshot, prepare_engine
from .local_model import LocalGeneration
from .pipeline import GroundedQA, result
from .settings import Settings


def register(commands):
    command = commands.add_parser("answer", help="answer a Turkish question from approved synthetic sources")
    command.add_argument("--question", required=True)
    command.add_argument("--config", type=Path, default=Path("configs/retrieval-part-06-8.yaml"))
    command.add_argument("--generation-config", type=Path, default=Path("configs/generation-part-07.yaml"))
    command.add_argument("--backend", choices=("faiss", "python-test-double"))
    command.add_argument("--embedding-descriptor")
    command.add_argument("--generation-descriptor")
    command.add_argument("--mode", choices=("DISABLED", "TEST_DOUBLE", "LOCAL_PRETRAINED"), default="DISABLED")
    command.add_argument("--path", choices=("conservative", "recovery"), default="recovery")
    command.add_argument("--format", choices=("text", "json"), default="text")
    command.add_argument("--timeout", type=int, help="per-generation hard deadline in seconds")
    command.add_argument("--filter", action="append", default=[], metavar="KEY=VALUE")
    command.add_argument("--allow-undated-fixtures", action="store_true")


def answer(args):
    root = checked_root(Path.cwd())
    settings = Settings(**read_json(root, args.generation_config)[0])
    if args.timeout is not None:
        settings = replace(settings, timeout_seconds=args.timeout)
    if args.mode == "DISABLED":
        return result("DISABLED", args.mode)
    if args.mode != "LOCAL_PRETRAINED" and args.generation_descriptor:
        raise ValueError("A generation descriptor requires explicit local mode")
    if args.mode == "LOCAL_PRETRAINED" and not args.embedding_descriptor:
        return result("MODEL_UNAVAILABLE", args.mode, reason="EMBEDDING_DESCRIPTOR_REQUIRED")
    with ExitStack() as workers:
        try:
            engine, profile, filters, _, _ = prepare_engine(root, args.config, args.backend, args.embedding_descriptor)
        except (FileNotFoundError, ImportError, RuntimeError):
            return result("MODEL_UNAVAILABLE", args.mode, reason="RETRIEVAL_RUNTIME_UNAVAILABLE")
        if profile.rerank_mode != "DISABLED" or profile.semantic_policy.require_nli:
            raise ValueError("The generation command requires the independent CPU retrieval profile")
        for item in args.filter:
            key, value = item.split("=", 1)
            filters[key] = value
        worker = None
        if args.mode == "LOCAL_PRETRAINED":
            try:
                worker = workers.enter_context(ModelWorker(
                    LocalGeneration, *_snapshot(root, args.generation_descriptor or settings.model), settings,
                    load_timeout=settings.load_seconds,
                ))
            except TimeoutError:
                return result("TIMEOUT", args.mode, reason="LOCAL_MODEL_LOAD_DEADLINE")
            except (OSError, ValueError, RuntimeError):
                return result("MODEL_UNAVAILABLE", args.mode)
        return GroundedQA(engine, profile, settings, args.mode, worker, path=args.path,
                          allow_undated=args.allow_undated_fixtures).answer(args.question, filters=filters)


def run(args):
    output = answer(args)
    if args.format == "json":
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(output["answer"])
        for source in output["citations"]:
            label = f"Madde {source['article']}" if source["article"] else "Kurgusal kaynak"
            print(f"[{source['id']}] {source['title']} · {label}")
    return int(output["status"] in {"MODEL_UNAVAILABLE", "INVALID_MODEL_OUTPUT", "TIMEOUT", "INTERNAL_ERROR"})
