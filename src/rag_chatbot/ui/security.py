"""Application boundaries for the single-user loopback server."""

import asyncio
import ipaddress
import json
import os
import re
import socket
import sys
from unicodedata import category

_SESSION = re.compile(r"[A-Za-z0-9_-]{8,64}")
_ASSET = re.compile(r"/(?:assets|static)/[A-Za-z0-9][A-Za-z0-9_./-]*")
_GET = {"/", "/config", "/config/", "/theme.css", "/favicon.ico", "/healthz",
        "/gradio_api/queue/data"}
_JOIN = "/gradio_api/queue/join"
_HEARTBEAT = "/gradio_api/heartbeat/"
_HEADERS = (
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
    (b"content-security-policy", (
        b"default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; "
        b"img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
        b"object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
    )),
)

BUSY = "Sistem meşgul. Biraz sonra yeniden deneyin."


def validate_question(question, limit):
    if type(question) is not str or not question.strip():
        raise ValueError("Lütfen bir soru yazın.")
    if len(question) > limit:
        raise ValueError(f"Soru en fazla {limit} karakter olabilir.")
    if any(category(character) in {"Cc", "Cf", "Cs"} and character not in "\n\t" for character in question):
        raise ValueError("Soru geçersiz bir karakter içeriyor.")
    return question.strip()


def configure_environment(temp_dir):
    # Remove framework configuration overrides, including uploads, cache,
    # analytics, API behavior and sharing, before Gradio is imported.
    for name in tuple(os.environ):
        if name.startswith("GRADIO_"):
            del os.environ[name]
    os.environ.update(
        GRADIO_ANALYTICS_ENABLED="False", GRADIO_TEMP_DIR=str(temp_dir),
        FASTAPI_OTEL_AUTO_CONFIGURE="false", TRANSFORMERS_VERBOSITY="error", HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
    )


def restrict_python_network(on_denied):
    """Prevent non-loopback Python socket calls in this dedicated CLI process."""
    def loopback(host):
        if host in ("localhost", b"localhost"):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def guard(event, args):
        if event == "socket.getaddrinfo":
            allowed = args[0] is None or loopback(args[0])
        elif event in {"socket.connect", "socket.sendto", "socket.bind"}:
            sock, address = args
            allowed = sock.family not in (socket.AF_INET, socket.AF_INET6) or loopback(address[0])
        else:
            return
        if not allowed:
            on_denied()
            raise PermissionError("Local UI blocks external Python network activity")

    sys.addaudithook(guard)


async def _reply(send, status, message):
    content = json.dumps({"detail": message}, ensure_ascii=False).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json; charset=utf-8"), *_HEADERS]})
    await send({"type": "http.response.body", "body": content})


def _unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return value


def _asset(path):
    return _ASSET.fullmatch(path) and all(segment not in ("", ".", "..") for segment in path[1:].split("/"))


class LocalBoundary:
    """Expose only the pinned UI, static assets, and one queued action."""

    def __init__(self, app, settings, answer_index):
        self.app, self.settings, self.answer_index = app, settings, answer_index
        self.hosts = {f"127.0.0.1:{settings.port}".encode(), f"localhost:{settings.port}".encode()}
        self.join_lock = asyncio.Lock()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        headers = dict(scope["headers"])
        if any(sum(name == field for name, _ in scope["headers"]) > 1
               for field in (b"host", b"origin", b"content-type", b"content-length")):
            return await _reply(send, 400, "İstek başlıkları geçersiz.")
        host = headers.get(b"host")
        origin = headers.get(b"origin")
        if host not in self.hosts or (origin is not None and origin != b"http://" + host):
            return await _reply(send, 403, "Yalnızca yerel arayüze erişilebilir.")
        path, method = scope["path"], scope["method"]
        raw_path = scope.get("raw_path", b"")
        if b"%" in raw_path or "\\" in path or "//" in path:
            return await _reply(send, 404, "Bu adres kullanılamıyor.")
        if method == "POST" and path == _JOIN:
            return await self._join(scope, receive, send, headers)
        is_heartbeat = path.startswith(_HEARTBEAT) and _SESSION.fullmatch(path[len(_HEARTBEAT):])
        if method not in {"GET", "HEAD"} or not (path in _GET or is_heartbeat or _asset(path)):
            return await _reply(send, 404, "Bu işlem kullanılamıyor.")
        query = scope["query_string"]
        if len(query) > 256:
            return await _reply(send, 400, "İstek geçersiz.")
        if path == "/gradio_api/queue/data" and not re.fullmatch(rb"session_hash=[A-Za-z0-9_-]{8,64}", query):
            return await _reply(send, 400, "Oturum bilgisi geçersiz.")
        return await self.app(scope, receive, self._secure_send(send))

    @staticmethod
    def _secure_send(send):
        async def forward(message):
            if message["type"] == "http.response.start":
                headers = [(name, value) for name, value in message.get("headers", ())
                           if name.lower() not in {key for key, _ in _HEADERS}]
                message = message | {"headers": [*headers, *_HEADERS]}
            await send(message)
        return forward

    async def _join(self, scope, receive, send, headers):
        if scope["query_string"] or headers.get(b"content-type", b"").split(b";", 1)[0] != b"application/json":
            return await _reply(send, 415, "Yalnızca soru isteği kabul edilir.")
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await _reply(send, 400, "İstek geçersiz.")
        if not 0 <= declared <= self.settings.request_bytes:
            return await _reply(send, 413, "İstek boyutu sınırı aşıldı.")
        body = bytearray()
        try:
            async with asyncio.timeout(self.settings.request_read_seconds):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    body.extend(message.get("body", b""))
                    if len(body) > self.settings.request_bytes:
                        return await _reply(send, 413, "İstek boyutu sınırı aşıldı.")
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            return await _reply(send, 408, "İstek zaman sınırını aştı.")
        try:
            payload = json.loads(body, object_pairs_hook=_unique_object)
        except (UnicodeError, ValueError, RecursionError):
            return await _reply(send, 400, "İstek geçersiz.")
        if (type(payload) is not dict or not set(payload) <= {"fn_index", "data", "event_data", "session_hash", "trigger_id"}
                or type(payload.get("fn_index")) is not int or payload["fn_index"] != self.answer_index
                or not isinstance(payload.get("session_hash"), str) or not _SESSION.fullmatch(payload["session_hash"])
                or type(payload.get("data")) is not list or len(payload["data"]) != 1
                or payload.get("event_data") is not None
                or (payload.get("trigger_id") is not None and type(payload["trigger_id"]) is not int)):
            return await _reply(send, 422, "Soru isteğinin biçimi geçersiz.")
        try:
            validate_question(payload["data"][0], self.settings.question_chars)
        except ValueError as error:
            return await _reply(send, 422, str(error))
        delivered = False
        full = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        secure_send = self._secure_send(send)

        async def respond(message):
            nonlocal full
            if message["type"] == "http.response.start":
                full = message["status"] == 503
                if full:
                    return await _reply(send, 503, BUSY)
            if not full:
                await secure_send(message)

        # Keep admission atomic while Gradio checks and increments its queue.
        async with self.join_lock:
            await self.app(scope, replay, respond)
