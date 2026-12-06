"""Offline Turkish answer command."""

import json
from dataclasses import replace
from pathlib import Path

from ..document_input import checked_root
from ..indexing_corpus import read_json
from .service import AnswerService, GENERATION_CONFIG, RETRIEVAL_CONFIG
from .settings import Settings


def register(commands):
    command = commands.add_parser("answer", help="answer a Turkish question from approved synthetic sources")
    command.add_argument("--question", required=True)
    command.add_argument("--config", type=Path, default=RETRIEVAL_CONFIG)
    command.add_argument("--generation-config", type=Path, default=GENERATION_CONFIG)
    command.add_argument("--backend", choices=("faiss", "python-test-double"))
    command.add_argument("--embedding-descriptor")
    command.add_argument("--generation-descriptor")
    command.add_argument(
        "--mode",
        choices=("DISABLED", "TEST_DOUBLE", "DETERMINISTIC_EXTRACTIVE", "LOCAL_PRETRAINED"),
        default="DISABLED",
    )
    command.add_argument("--path", choices=("conservative", "recovery"), default="recovery")
    command.add_argument("--format", choices=("text", "json"), default="text")
    command.add_argument("--timeout", type=int, help="per-generation hard deadline in seconds")
    command.add_argument("--filter", action="append", default=[], metavar="KEY=VALUE")
    command.add_argument("--allow-undated-fixtures", action="store_true")
    command.add_argument("--deny-worker-network", action="store_true")


def answer(args):
    root = checked_root(Path.cwd())
    settings = Settings(**read_json(root, args.generation_config)[0])
    if args.timeout is not None:
        settings = replace(settings, timeout_seconds=args.timeout)
    with AnswerService(root, settings, args.mode) as service:
        service.start(args.config, args.backend, args.embedding_descriptor, args.generation_descriptor,
                      path=args.path, allow_undated=args.allow_undated_fixtures, filters=args.filter, strict=True,
                      network_denied=args.deny_worker_network)
        return service.answer(args.question)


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
