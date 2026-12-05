"""Command line entry point for validating the offline configuration."""

import argparse
import json
import sys
from pathlib import Path

from .config import load_runtime


def main(argv: list[str] | None = None) -> int:
    # Terminal and redirected output use the same encoding on Windows.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="rag-chatbot", description="Offline RAG development tools")
    parser.add_argument("--check-config", type=Path, metavar="PATH", help="validate a local baseline configuration")
    commands = parser.add_subparsers(dest="command")
    for name in ("build-index", "query"):
        command = commands.add_parser(name, help="run the offline synthetic baseline")
        command.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
        command.add_argument("--fixtures", type=Path, default=Path("tests/fixtures/baseline"))
        command.add_argument("--backend", choices=("python-test-double", "faiss"), default="python-test-double")
        if name == "query":
            command.add_argument("--question", required=True)
            command.add_argument("--method", choices=("dense", "sparse", "hybrid"), default="hybrid")
    from .ingestion_cli import register

    register(commands)
    from . import indexing_cli

    indexing_cli.register(commands)
    from . import retrieval_cli

    retrieval_cli.register(commands)
    from .grounded import cli as answer_cli

    answer_cli.register(commands)
    from .ui import server as ui_server

    ui_server.register(commands)
    args = parser.parse_args(argv)
    if args.command:
        if args.check_config is not None:
            parser.error("--check-config is a separate operation")
        if args.command == "serve":
            try:
                return ui_server.run(args)
            except (OSError, TypeError, ValueError, KeyError, ImportError, RuntimeError):
                parser.error("Yerel arayüz başlatılamadı. UI bağımlılıklarını, ayarları ve bağlantı noktasını denetleyin.")
        if args.command == "answer":
            try:
                return answer_cli.run(args)
            except (ValueError, TypeError, OSError, KeyError):
                parser.error("Yanıt işlemi başlatılamadı. Yerel yapılandırmayı ve kaynakları denetleyin.")
        if args.command in retrieval_cli.COMMANDS:
            try:
                output = retrieval_cli.run(args)
            except ImportError:
                parser.error("requested retrieval backend dependencies are unavailable")
            except (ValueError, TypeError, OSError, KeyError, AttributeError):
                parser.error("retrieval operation rejected; review the frozen inputs and local configuration")
            print(json.dumps(output, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False))
            return 0
        if args.command in indexing_cli.COMMANDS:
            try:
                output = indexing_cli.run(args)
            except ImportError:
                parser.error("requested index or embedding backend dependencies are unavailable")
            except (ValueError, TypeError, OSError, KeyError, AttributeError) as exc:
                parser.error(f"indexing operation rejected: {exc}")
            print(json.dumps(output, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False))
            return 0
        if args.command not in {"build-index", "query"}:
            from .ingestion_cli import run

            try:
                output = run(args)
            except (ValueError, TypeError, OSError, KeyError, AttributeError):
                parser.error("local document operation rejected; check the input path, policy and manifest")
            print(json.dumps(output, ensure_ascii=True, sort_keys=True, indent=2))
            return 0
        from .pipeline import Pipeline

        try:
            pipeline = Pipeline(args.fixtures, args.config, backend=args.backend)
            output = (
                {"index": pipeline.manifest(), "fixtures": pipeline.fixtures}
                if args.command == "build-index" else pipeline.answer(args.question, args.method)
            )
        except (OSError, ValueError, KeyError, ImportError) as exc:
            parser.error(f"baseline error: {exc}")
        print(json.dumps(output, ensure_ascii=True, indent=2))
        return int(output.get("status") == "ERROR")
    if args.check_config is None:
        parser.print_help()
        return 0
    try:
        runtime = load_runtime(args.check_config)
    except (OSError, ValueError) as exc:
        parser.error(f"configuration error: {exc}")
    print(f"CPU offline configuration: {runtime.chunk_size}/{runtime.chunk_overlap} characters")
    return 0
