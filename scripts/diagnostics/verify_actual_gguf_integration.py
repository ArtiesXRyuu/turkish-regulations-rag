"""Verify real local Qwen3-1.7B-GGUF:Q8_0 execution through shared AnswerService, CLI, and local-only Gradio UI.

Produces:
  - evidence/architecture-remediation-part-10-1b/actual-gguf-service-cli-ui-verification.json
"""

from __future__ import annotations

import json
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from check_part_08_ui import answer as ui_answer, fetch as ui_fetch  # noqa: E402
from rag_chatbot.grounded.service import (  # noqa: E402
    AnswerService,
    BERT_DESCRIPTOR,
    CANDIDATE_B_CONFIG,
    RETRIEVAL_CONFIG,
)
from rag_chatbot.grounded.settings import Settings  # noqa: E402
from rag_chatbot.indexing_corpus import read_json  # noqa: E402

OUT_PATH = REPO_ROOT / "evidence/architecture-remediation-part-10-1b/actual-gguf-service-cli-ui-verification.json"
OPENER = build_opener(ProxyHandler({}))


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_is_closed(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) != 0


def _verify_shared_service() -> dict[str, Any]:
    cfg = Settings(**read_json(REPO_ROOT, CANDIDATE_B_CONFIG)[0])
    t_start = time.perf_counter()
    with AnswerService(REPO_ROOT, cfg, "LOCAL_PRETRAINED") as svc:
        svc.start(
            RETRIEVAL_CONFIG, "faiss", BERT_DESCRIPTOR, None,
            allow_undated=True, network_denied=False,  # Candidate B MUST force network_denied=True!
        )
        startup_ms = round((time.perf_counter() - t_start) * 1000, 2)
        health = svc.health()
        if not health.get("ready") or not health.get("worker_network_denied"):
            raise RuntimeError(f"AnswerService failed mandatory local GGUF readiness/seccomp check: {health}")

        # 1) Answerable question
        t1 = time.perf_counter()
        ans_ok = svc.answer("Kayıt yenilemede hangi belge verilir?")
        ok_ms = round((time.perf_counter() - t1) * 1000, 2)

        # 2) Unsupported negative question (must deliberately abstain with 0 citations)
        t2 = time.perf_counter()
        ans_neg = svc.answer("Kurgusal burs başvurusu için hangi belge gerekir?")
        neg_ms = round((time.perf_counter() - t2) * 1000, 2)

        # 3) Ambiguous/LLM-invoked multi-requirement question to verify real GGUF inference through AnswerService
        t3 = time.perf_counter()
        ans_llm = svc.answer(
            "Geçiş aşamasında müracaat kaç gün açık ve teslim alındısı haftanın hangi günü düzenlenir?"
        )
        llm_ms = round((time.perf_counter() - t3) * 1000, 2)

        worker_ref = svc.worker
    worker_closed = bool(worker_ref is None or worker_ref.dead or worker_ref.process.exitcode is not None)
    return {
        "verified": (
            health["ready"] is True
            and health["model_ready"] is True
            and health["worker_network_denied"] is True
            and health["architecture"] == "candidate-b-v1"
            and ans_ok["status"] == "ANSWERED"
            and ans_neg["status"] in {"INSUFFICIENT_EVIDENCE", "AMBIGUOUS_QUESTION", "INELIGIBLE_SOURCE"}
            and ans_neg["citations"] == []
            and worker_closed
        ),
        "startup_ms": startup_ms,
        "health": health,
        "worker_cleanly_closed": worker_closed,
        "cases": {
            "direct_answerable": {
                "status": ans_ok["status"],
                "mode": ans_ok["mode"],
                "citation_ids": [c["id"] for c in ans_ok["citations"]],
                "answer_preview": (ans_ok.get("answer") or "")[:180],
                "elapsed_ms": ok_ms,
                "model_calls": ans_ok.get("diagnostics", {}).get("model_calls"),
            },
            "negative_unsupported": {
                "status": ans_neg["status"],
                "reason": ans_neg.get("reason"),
                "citation_count": len(ans_neg["citations"]),
                "elapsed_ms": neg_ms,
                "model_calls": ans_neg.get("diagnostics", {}).get("model_calls"),
            },
            "multi_requirement": {
                "status": ans_llm["status"],
                "citation_ids": [c["id"] for c in ans_llm["citations"]],
                "elapsed_ms": llm_ms,
                "model_calls": ans_llm.get("diagnostics", {}).get("model_calls"),
                "prompt_tokens_total": ans_llm.get("diagnostics", {}).get("prompt_tokens_total"),
            },
        },
    }


def _verify_cli() -> dict[str, Any]:
    cli_bin = str(REPO_ROOT / ".venv/bin/rag-chatbot")
    cmd = [
        cli_bin,
        "answer",
        "--generation-config", str(CANDIDATE_B_CONFIG),
        "--mode", "LOCAL_PRETRAINED",
        "--backend", "faiss",
        "--embedding-descriptor", BERT_DESCRIPTOR,
        "--allow-undated-fixtures",
        "--format", "json",
        "--question", "Kayıt yenilemede hangi belge verilir?",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    payload = json.loads(proc.stdout) if proc.returncode == 0 and proc.stdout.strip() else None
    return {
        "verified": (
            proc.returncode == 0
            and isinstance(payload, dict)
            and payload.get("status") == "ANSWERED"
            and payload.get("mode") == "LOCAL_PRETRAINED"
            and bool(payload.get("citations"))
            and all(c["id"].startswith("S") for c in payload["citations"])
        ),
        "command": " ".join(cmd[1:]),
        "returncode": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "status": payload.get("status") if payload else None,
        "mode": payload.get("mode") if payload else None,
        "citation_ids": [c["id"] for c in payload.get("citations", [])] if payload else [],
        "answer_preview": (payload.get("answer") or "")[:180] if payload else None,
        "stderr_tail": proc.stderr[-300:] if proc.stderr else "",
    }


def _verify_local_gradio_ui() -> dict[str, Any]:
    port = _pick_ephemeral_port()
    base = f"http://127.0.0.1:{port}"
    cli_bin = str(REPO_ROOT / ".venv/bin/rag-chatbot")
    cmd = [
        cli_bin,
        "serve",
        "--mode", "LOCAL_PRETRAINED",
        "--generation-config", str(CANDIDATE_B_CONFIG),
        "--embedding-descriptor", BERT_DESCRIPTOR,
        "--generation-descriptor", "qwen3-1.7b-q8_0",
        "--allow-undated-fixtures",
        "--port", str(port),
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    health: dict[str, Any] | None = None
    ready_ms: float | None = None
    try:
        # Poll /healthz until READY (or 90s timeout)
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"rag-chatbot serve exited early with code {proc.returncode}")
            try:
                with OPENER.open(Request(base + "/healthz"), timeout=2) as resp:
                    if resp.status == 200:
                        health = json.load(resp)
                        ready_ms = round((time.perf_counter() - t0) * 1000, 2)
                        break
            except (URLError, HTTPError, OSError):
                time.sleep(0.5)
        if not health or not health.get("ready"):
            raise RuntimeError(f"Local Gradio UI did not become ready within 90s (last health={health})")

        with ui_fetch(base, "/") as root_resp:
            root_status = root_resp.status
            csp = root_resp.headers.get("Content-Security-Policy", "")
            root_html = root_resp.read().decode("utf-8", errors="replace")
        with ui_fetch(base, "/config") as cfg_resp:
            ui_cfg = json.load(cfg_resp)
        event, = [d for d in ui_cfg["dependencies"] if d["queue"]]

        # Real Gradio queue requests against live Qwen3-1.7B-GGUF:Q8_0 service
        case_direct = ui_answer(base, event["id"], "Kayıt yenilemede hangi belge verilir?")
        case_negative = ui_answer(base, event["id"], "Kurgusal burs başvurusu için hangi belge gerekir?")

        # Host-header boundary check (must return 403)
        with ui_fetch(base, "/", headers={"Host": "outside.invalid"}) as host_resp:
            host_status = host_resp.status
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    time.sleep(0.5)
    closed = _port_is_closed(port)
    return {
        "verified": (
            health is not None
            and health.get("ready") is True
            and health.get("model_ready") is True
            and health.get("worker_network_denied") is True
            and root_status == 200
            and "connect-src 'self'" in csp
            and "Üniversite Mevzuat Asistanı" in root_html
            and case_direct["http_status"] == 200
            and case_direct["source_count"] >= 1
            and "[S1]" in case_direct["source_cards"]
            and case_negative["http_status"] == 200
            and case_negative["source_count"] == 0
            and host_status == 403
            and proc.returncode == 0
            and closed
        ),
        "bind": f"127.0.0.1:{port}",
        "startup_ready_ms": ready_ms,
        "healthz": health,
        "root_http": root_status,
        "csp_has_connect_self": "connect-src 'self'" in csp,
        "host_header_rejection_http": host_status,
        "shutdown_exit_code": proc.returncode,
        "socket_closed_after_shutdown": closed,
        "cases": {
            "direct_answerable": {
                "http_status": case_direct["http_status"],
                "status_banner": case_direct["status"][:120],
                "source_count": case_direct["source_count"],
                "has_neutral_s1_card": "[S1]" in case_direct["source_cards"],
                "elapsed_ms": round(case_direct["elapsed_ms"], 2),
            },
            "negative_unsupported": {
                "http_status": case_negative["http_status"],
                "status_banner": case_negative["status"][:120],
                "source_count": case_negative["source_count"],
                "elapsed_ms": round(case_negative["elapsed_ms"], 2),
            },
        },
    }


def main() -> int:
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    report = {
        "schema_version": "part-10-1b-actual-gguf-integration-v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head,
        "model": "Qwen/Qwen3-1.7B-GGUF:Q8_0",
        "config": str(CANDIDATE_B_CONFIG),
        "embedding_descriptor": BERT_DESCRIPTOR,
        "shared_answer_service": _verify_shared_service(),
        "cli_answer_command": _verify_cli(),
        "local_gradio_ui": _verify_local_gradio_ui(),
    }
    report["all_verified"] = bool(
        report["shared_answer_service"]["verified"]
        and report["cli_answer_command"]["verified"]
        and report["local_gradio_ui"]["verified"]
    )
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_verified": report["all_verified"],
        "service": report["shared_answer_service"]["verified"],
        "cli": report["cli_answer_command"]["verified"],
        "ui": report["local_gradio_ui"]["verified"],
    }, indent=2))
    return 0 if report["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
