#!/usr/bin/env python3
"""Check a running loopback UI over its actual Gradio queue protocol."""

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

OPENER = build_opener(ProxyHandler({}))
QUESTIONS = {
    "direct": "Kayıt yenilemede hangi belge verilir?",
    "paraphrase": "Kaçırılan sınavın yerine yapılan oturum haftanın hangi gününde?",
    "temporal": "Geçiş aşamasında müracaat kaç gün açık?",
    "multi_source": "Geçiş aşamasında müracaat kaç gün açık ve teslim alındısı haftanın hangi günü düzenlenir?",
    "unsupported": "Kurgusal burs başvurusu için hangi belge gerekir?",
    "privacy_sentinel": "PART08_PRIVATE_SAMPLE_a1c317 hangi kurumda kayıtlı?",
}


def fetch(base, path, *, data=None, headers=None):
    try:
        return OPENER.open(Request(base + path, data=data, headers=headers or {}), timeout=45)
    except HTTPError as error:
        return error


def action(base, event, question, *, extras=None):
    session = uuid4().hex
    body = {"fn_index": event, "data": [question], "event_data": None, "session_hash": session}
    body.update(extras or {})
    return session, fetch(base, "/gradio_api/queue/join", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})


def answer(base, event, question):
    started = perf_counter()
    session, admission = action(base, event, question)
    with admission:
        if admission.status != 200:
            return {"http_status": admission.status, "message": json.load(admission)["detail"]}
        identifier = json.load(admission)["event_id"]
    process_started = None
    with fetch(base, "/gradio_api/queue/data?session_hash=" + session) as stream:
        if stream.status != 200:
            raise RuntimeError(f"Unexpected queue response: {stream.status}")
        for line in stream:
            if not line.startswith(b"data: "):
                continue
            record = json.loads(line[6:])
            if record.get("event_id") != identifier:
                continue
            if record["msg"] == "process_starts":
                process_started = perf_counter()
            if record["msg"] == "process_completed":
                data = record["output"].get("data", [])
                if not record["success"] or len(data) != 6:
                    raise RuntimeError("UI returned an incomplete queued response")
                return {
                    "http_status": 200, "status": data[0], "answer": data[1],
                    "source_count": data[2].count('class="rag-source"'), "source_cards": data[2],
                    "elapsed_ms": (perf_counter() - started) * 1000,
                    "queue_wait_ms": (process_started - started) * 1000 if process_started else None,
                }
    raise RuntimeError("UI queue closed without a completed answer")


def checks(base):
    with fetch(base, "/") as response:
        assert response.status == 200
        assert "connect-src 'self'" in response.headers["Content-Security-Policy"]
        assert "Üniversite Mevzuat Asistanı" in response.read().decode()
    with fetch(base, "/config") as response:
        config = json.load(response)
    event, = [dependency for dependency in config["dependencies"] if dependency["queue"]]
    dispatch = config["dependencies"][event["trigger_after"]]
    assert len(dispatch["targets"]) == 2 and event["api_visibility"] == "private"
    assert config["run_history"] is False and config["analytics_enabled"] is False
    with fetch(base, "/healthz") as response:
        health = json.load(response)
    results = {"health": health, "gradio": config["version"], "root_http": 200, "history": False,
               "analytics": False, "events": dispatch["targets"], "cases": {}, "security": {}}
    for name, question in QUESTIONS.items():
        results["cases"][name] = answer(base, event["id"], question)
    if health["ready"]:
        for name in ("direct", "paraphrase", "temporal"):
            assert results["cases"][name]["source_count"] == 1, name
        assert results["cases"]["multi_source"]["source_count"] == 2
        assert results["cases"]["unsupported"]["source_count"] == 0
    security = results["security"]
    for name, question in {"empty": "", "blank": "  ", "oversized": "ı" * 601, "invalid_type": {"path": "/tmp/synthetic.txt"},
                           "control_character": "örnek\x00soru"}.items():
        _, response = action(base, event["id"], question)
        with response:
            security[name] = response.status
            assert response.status == 422
    _, invalid = action(base, event["id"], QUESTIONS["direct"], extras={"fn_index": 9})
    with invalid:
        security["invalid_event"] = invalid.status
        assert invalid.status == 422
    with tempfile.TemporaryDirectory(prefix="rag-ui-check-") as temporary:
        sentinel = Path(temporary) / "fixture.txt"
        sentinel.write_text("PART08_SYNTHETIC_FILE_SENTINEL")
        alias = Path(temporary) / "alias.txt"
        alias.symlink_to(sentinel)
        routes = {
            "file": ("/gradio_api/file=" + quote(str(sentinel)), None, None, 404),
            "file_alias": ("/gradio_api/file/" + quote(str(alias)), None, None, 404),
            "non_asset_path": ("/assets/%2e%2e/" + sentinel.name, None, None, 404),
            "upload": ("/gradio_api/upload", b"--demo\r\n", {"Content-Type": "multipart/form-data; boundary=demo"}, 404),
            "upload_oversized": ("/gradio_api/upload", b"x" * 16384, {"Content-Type": "multipart/form-data"}, 404),
            "upload_malformed": ("/gradio_api/upload", b"broken", {"Content-Type": "multipart/form-data"}, 404),
            "multipart_to_queue": ("/gradio_api/queue/join", b"bad", {"Content-Type": "multipart/form-data"}, 415),
            "oversized_request": ("/gradio_api/queue/join", b" " * 8193, {"Content-Type": "application/json"}, 413),
            "malformed_json": ("/gradio_api/queue/join", b"{", {"Content-Type": "application/json"}, 400),
            "host": ("/", None, {"Host": "outside.invalid"}, 403),
            "origin": ("/", None, {"Origin": "http://outside.invalid"}, 403),
            "direct_api": ("/gradio_api/run/predict", b"{}", {"Content-Type": "application/json"}, 404),
            "history": ("/gradio_api/runs", None, None, 404),
            "monitoring": ("/monitoring", None, None, 404),
        }
        for name, (path, data, headers, expected) in routes.items():
            with fetch(base, path, data=data, headers=headers) as response:
                security[name] = response.status
                assert response.status == expected, (name, response.status)
                assert b"PART08_SYNTHETIC_FILE_SENTINEL" not in response.read()
    results["cases"]["script_like_text"] = answer(base, event["id"], "<script>PART08_HTML_SAMPLE</script>")
    assert "PART08_HTML_SAMPLE" not in results["cases"]["script_like_text"]["answer"]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Expected a local TCP port")
    print(json.dumps(checks(f"http://127.0.0.1:{args.port}"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
