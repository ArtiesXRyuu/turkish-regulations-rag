"""Model-free contracts for the optional UI boundary and source presentation."""

import asyncio
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace

from rag_chatbot.ui.rendering import cards, safe_source_url
from rag_chatbot.ui.security import LocalBoundary, validate_question
from rag_chatbot.ui.settings import UISettings


class UIPolicyTests(unittest.TestCase):
    def test_immutable_security_defaults(self):
        for options in ({"bind": "0.0.0.0"}, {"share": True}, {"uploads": True}, {"analytics": True},
                        {"concurrency": 2}, {"waiting_requests": 3}, {"serve_user_files": True},
                        {"log_content": True}, {"persist_history": True}, {"request_bytes": 9000},
                        {"port": True}, {"port": 80}, {"share": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                UISettings(**options)
        self.assertEqual(replace(UISettings(), port=7862).port, 7862)

    def test_turkish_question_validation(self):
        question = "  Geçici MADDE 3 uyarınca öğrenci, ölçütü nasıl değerlendirir?  "
        self.assertEqual(validate_question(question, 600), question.strip())
        for invalid in ("", "\t  ", "\ud800", "\u202eörnek", "örnek\x00", None, ["a"], "ç" * 601):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                validate_question(invalid, 600)

    def test_link_policy(self):
        safe = "https://oidb.kku.edu.tr/kural"
        self.assertEqual(safe_source_url(safe, synthetic=False), safe)
        for url in (safe, "https://outside.invalid/"):
            self.assertIsNone(safe_source_url(url, synthetic=True))
        for url in ("http://oidb.kku.edu.tr/kural", "javascript:example", "file:///tmp/demo", "data:text/plain,a",
                    "https://example@oidb.kku.edu.tr/kural", "https://oidb.kku.edu.tr.evil.invalid/kural",
                    safe + "%0a", safe + "%250a", safe + "?next=https://outside.invalid", safe + "\\bad"):
            with self.subTest(url=url):
                self.assertIsNone(safe_source_url(url, synthetic=False))

    def test_cards_escape_markup_and_render_only_matching_versions(self):
        row = {"title": "<b>Sentetik</b>", "document_id": "doc", "document_version_id": "revision-a",
               "document_type": "xlsx", "institution": "Synthetic", "source_url": "https://oidb.kku.edu.tr/kural"}
        witness = {"id": "E2", "chunk_id": "chunk", "document_id": "doc", "document_version_id": "revision-a",
                   "synthetic": True, "quote": "<script>örnek</script>", "page": 3,
                   "locations": [{"worksheet_name": "Çizelge", "row": 2, "column": 1}]}
        index = SimpleNamespace(by_id={"chunk": row})
        output = {"status": "ANSWERED", "citations": [witness, witness, witness | {"document_version_id": "wrong"}]}
        result = cards(output, index)
        self.assertEqual(result.count("<article "), 1)
        self.assertIn("[E2]", result)
        self.assertIn("&lt;script&gt;", result)
        self.assertIn("Çizelge", result)
        self.assertNotIn("Fiziksel sayfa", result)
        self.assertNotIn("href=", result)
        self.assertEqual(cards(output | {"status": "TIMEOUT"}, index), "")


class TestBoundary(unittest.TestCase):
    def run_request(self, path, method, *, headers=(), chunks=(), query=b""):
        calls, sent = [], []
        async def app(scope, receive, send):
            calls.append(scope["path"])
            if method == "POST":
                await receive()
            await send({"type": "http.response.start", "status": 200})
            await send({"type": "http.response.body", "body": b"ok"})

        pending = iter(chunks)
        async def receive():
            return next(pending)
        async def send(message):
            sent.append(message)

        boundary = LocalBoundary(app, UISettings(), 1)
        asyncio.run(boundary({"type": "http", "path": path, "raw_path": path.encode(), "method": method,
                              "headers": [(b"host", b"127.0.0.1:7860"), *headers], "query_string": query}, receive, send))
        return sent[0]["status"], calls

    def test_deny_unrelated_routes_before_reading_request(self):
        for path, method in (("/gradio_api/upload", "POST"), ("/gradio_api/file=/tmp/sample.txt", "GET"),
                             ("/gradio_api/run/predict", "POST"), ("/assets/../demo.txt", "GET")):
            with self.subTest(path=path):
                self.assertEqual(self.run_request(path, method), (404, []))

    def test_body_limit_counts_actual_bytes_without_declared_length(self):
        chunks = [{"type": "http.request", "body": b"x" * 4096, "more_body": True}] * 2
        chunks.append({"type": "http.request", "body": b"x", "more_body": False})
        self.assertEqual(self.run_request("/gradio_api/queue/join", "POST",
                         headers=[(b"content-type", b"application/json")], chunks=chunks), (413, []))

    def test_only_known_question_event_passes(self):
        for index, expected, count in ((1, 200, 1), (2, 422, 0)):
            body = json.dumps({"fn_index": index, "session_hash": "synthetic_tab", "data": ["Örnek soru?"]}).encode()
            status, calls = self.run_request("/gradio_api/queue/join", "POST", headers=[(b"content-type", b"application/json")],
                                             chunks=[{"type": "http.request", "body": body}])
            self.assertEqual((status, len(calls)), (expected, count))
