"""Local server entry point with private application resources."""

import logging
from contextlib import asynccontextmanager
from importlib.metadata import version
import socket
import signal
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ..grounded.gguf_runtime import ALLOWED_GGUF_MODELS
from ..grounded.service import (
    AnswerService,
    BERT_DESCRIPTOR,
    CANDIDATE_B_CONFIG,
    DETERMINISTIC_RESEARCH_CONFIG,
    GENERATION_CONFIG,
    RETRIEVAL_CONFIG,
)
from ..grounded.settings import Settings
from ..indexing_corpus import read_json
from .presentation import CSS, build_ui
from .security import LocalBoundary, configure_environment, restrict_python_network
from .settings import UISettings

GENERATION_DESCRIPTOR = Settings().model
DEFAULT_CONFIG = Path("configs/ui-part-08.yaml")


def register(commands):
    command = commands.add_parser("serve", help="Yerel Gradio araştırma arayüzünü başlat")
    command.add_argument(
        "--mode",
        choices=("LOCAL_PRETRAINED", "DETERMINISTIC_EXTRACTIVE", "TEST_DOUBLE", "DISABLED"),
        default="LOCAL_PRETRAINED",
    )
    command.add_argument("--ui-config", type=Path, default=DEFAULT_CONFIG)
    command.add_argument("--retrieval-config", choices=(str(RETRIEVAL_CONFIG),), default=str(RETRIEVAL_CONFIG))
    command.add_argument(
        "--generation-config",
        choices=(str(GENERATION_CONFIG), str(CANDIDATE_B_CONFIG), str(DETERMINISTIC_RESEARCH_CONFIG)),
        default=str(GENERATION_CONFIG),
    )
    command.add_argument("--embedding-descriptor", choices=(BERT_DESCRIPTOR,))
    command.add_argument(
        "--generation-descriptor",
        choices=(GENERATION_DESCRIPTOR, *tuple(sorted(ALLOWED_GGUF_MODELS))),
    )
    command.add_argument("--port", type=int)
    command.add_argument("--allow-undated-fixtures", action="store_true")
    command.add_argument("--deny-worker-network", action="store_true",
                         help="Model işçisi için Linux ağ yalıtımı zorunlu olsun")


def create_app(service, settings, allow_undated, blocked, *, cleanup=None):
    import gradio as gr
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    if gr.__version__ != "6.33.0":
        raise RuntimeError("Install the pinned Gradio UI profile")
    demo, answer_index = build_ui(service, settings, allow_undated)
    if demo.share != settings.share:
        raise RuntimeError("Public sharing is disabled")
    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            service.close()
            if cleanup is not None:
                cleanup()

    telemetry = {"tracing": False, "metrics": False, "logs": False, "operation_spans": False, "auto_configure": False}
    api = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, telemetry=telemetry, lifespan=lifespan)

    @api.get("/healthz", include_in_schema=False)
    def health():
        status = service.health()
        return JSONResponse(
            {key: status[key] for key in ("ready", "index_ready", "model_ready", "mode", "state", "worker_network_denied")} | {"live": True},
            status_code=200 if status["ready"] else 503,
        )

    theme = gr.themes.Base(primary_hue="emerald", neutral_hue="slate", font=["system-ui", "sans-serif"],
                           font_mono=["monospace"]).set(
        body_background_fill="#f4f7f9", body_text_color="#202b29",
        body_background_fill_dark="#f4f7f9", body_text_color_dark="#202b29",
        body_text_color_subdued="#425851", body_text_color_subdued_dark="#425851",
        input_placeholder_color="#425851", input_placeholder_color_dark="#425851",
    )
    gr.mount_gradio_app(
        api, demo, path="/", server_name=settings.bind, server_port=settings.port,
        app_kwargs={"telemetry": telemetry, "docs_url": None, "redoc_url": None, "openapi_url": None},
        footer_links=[], run_history=False, allowed_paths=[], blocked_paths=[str(path) for path in blocked],
        show_error=False, max_file_size=1, ssr_mode=False, pwa=False, enable_monitoring=False,
        mcp_server=False, theme=theme, css=CSS,
    )
    return LocalBoundary(api, settings, answer_index)


def run(args):
    def interrupt(_signal, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        return _serve(args)
    except KeyboardInterrupt:
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous)


def _serve(args):
    settings = UISettings(**read_json(Path.cwd(), args.ui_config)[0])
    if args.port is not None:
        settings = replace(settings, port=args.port)
    generation = Settings(**read_json(Path.cwd(), Path(args.generation_config))[0])
    settings = replace(settings, question_chars=min(settings.question_chars, generation.question_chars))
    real_gen = args.mode == "LOCAL_PRETRAINED"
    real_retrieval = args.mode in {"LOCAL_PRETRAINED", "DETERMINISTIC_EXTRACTIVE"}
    if not real_retrieval and args.embedding_descriptor:
        raise ValueError("Embedding descriptors require local pretrained or deterministic extractive mode")
    if not real_gen and (args.generation_descriptor or args.deny_worker_network):
        raise ValueError("Model descriptors require local pretrained mode")
    if version("gradio") != "6.33.0":
        raise RuntimeError("Install the pinned Gradio UI profile")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.captureWarnings(True)
    logger = logging.getLogger("rag_chatbot.ui")
    for name in ("gradio", "httpx", "httpcore", "transformers", "huggingface_hub", "faiss", "py.warnings"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    started = perf_counter()
    root = Path.cwd()
    temporary = TemporaryDirectory(prefix="rag-ui-")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener, temporary as temp:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((settings.bind, settings.port))
        configure_environment(Path(temp))
        restrict_python_network(lambda: logger.warning("Yerel ağ politikası bir bağlantıyı engelledi."))
        import uvicorn

        with AnswerService(root, generation, args.mode) as service:
            service.start(
                Path(args.retrieval_config),
                "faiss" if real_retrieval else "python-test-double",
                args.embedding_descriptor or (BERT_DESCRIPTOR if real_retrieval else None),
                args.generation_descriptor or (generation.model if real_gen else None),
                allow_undated=args.allow_undated_fixtures,
                network_denied=args.deny_worker_network,
            )
            app = create_app(service, settings, args.allow_undated_fixtures, (root, Path.home(), Path(temp)),
                             cleanup=temporary.cleanup)
            config = uvicorn.Config(
                app, host=settings.bind, port=settings.port, access_log=False, proxy_headers=False,
                server_header=False, ws="none", http="h11", timeout_keep_alive=3, limit_concurrency=32,
                timeout_graceful_shutdown=settings.shutdown_seconds, log_level="critical",
            )
            logger.info("Yerel arayüz: http://%s:%s · durum=%s · hazırlık_ms=%.1f · indeks_ms=%.1f · model_ms=%.1f",
                        settings.bind, settings.port, service.state, (perf_counter() - started) * 1000,
                        service.startup_ms.get("retrieval", 0), service.startup_ms.get("generation", 0))
            uvicorn.Server(config).run(sockets=[listener])
    return 0
