"""Small synthetic boundary fixtures for local ingestion and UI validation."""

import asyncio
import io
import json
import os
from pathlib import Path
import zipfile

import pytest

from rag_chatbot.document_input import LimitExceeded, Limits, check_xml, preflight, read_local
from rag_chatbot.document_parsers import parse_bytes
from rag_chatbot.ui.security import LocalBoundary
from rag_chatbot.ui.settings import UISettings


def test_regular_file_size_is_checked_on_the_open_descriptor(tmp_path):
    (tmp_path / "small.txt").write_bytes(b"fiction")
    assert read_local(tmp_path, Path("small.txt"), 7) == b"fiction"
    with pytest.raises(LimitExceeded):
        read_local(tmp_path, Path("small.txt"), 6)
    with pytest.raises(ValueError):
        read_local(tmp_path, tmp_path / "small.txt", 7)


@pytest.mark.linux
@pytest.mark.skipif(os.name != "posix", reason="POSIX descriptor checks require Linux verification")
def test_local_links_and_nonregular_files_are_refused(tmp_path):
    (tmp_path / "approved.txt").write_text("fiction")
    (tmp_path / "alias.txt").symlink_to(tmp_path / "approved.txt")
    os.mkfifo(tmp_path / "pipe")
    for name in ("alias.txt", "pipe"):
        with pytest.raises(ValueError):
            read_local(tmp_path, Path(name), 100)


def test_xml_nesting_and_package_member_budget():
    assert check_xml(b"<specimen>fiction</specimen>") == 0
    with pytest.raises(LimitExceeded):
        check_xml(b"<entry>" * 129 + b"</entry>" * 129)
    with pytest.raises(ValueError):
        check_xml(b"<!DOCTYPE specimen><specimen/>")

    package = io.BytesIO()
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<document/>")
        archive.writestr("word/metadata.xml", "<metadata/>")
    data = package.getvalue()
    preflight(data, "docx", Limits(archive_members=3))
    assert parse_bytes("synthetic", "docx", data, Limits(archive_members=2)).status == "LIMIT_EXCEEDED"


async def boundary_request(path, *, body=b"", headers=(), query=b""):
    captured, forwarded = [], []
    async def app(scope, receive, send):
        forwarded.append(scope["path"])

    async def receive():
        return {"type": "http.request", "body": body}

    async def send(message):
        captured.append(message)

    middleware = LocalBoundary(app, UISettings(), 1)
    await middleware({"type": "http", "method": "POST" if body else "GET", "path": path,
                      "raw_path": path.encode(), "query_string": query,
                      "headers": [(b"host", b"127.0.0.1:7860"), *headers]}, receive, send)
    assert not forwarded
    return captured[0]["status"]


def test_invalid_session_and_ambiguous_request_headers_are_rejected():
    assert asyncio.run(boundary_request("/gradio_api/queue/data", query=b"session_hash=short")) == 400
    assert asyncio.run(boundary_request("/", headers=((b"host", b"localhost:7860"),))) == 400


def test_duplicate_json_keys_do_not_reach_the_queue():
    body = b'{"session_hash":"synthetic_tab","data":["Soru?"],"fn_index":1,"fn_index":1}'
    assert asyncio.run(boundary_request(
        "/gradio_api/queue/join", body=body, headers=((b"content-type", b"application/json"),),
    )) == 400


@pytest.mark.parametrize("question", [None, ["synthetic"], {"question": "fiction"}])
def test_nontext_questions_fail_closed(question):
    body = json.dumps({"session_hash": "synthetic_tab", "data": [question], "fn_index": 1}).encode()
    assert asyncio.run(boundary_request(
        "/gradio_api/queue/join", body=body, headers=((b"content-type", b"application/json"),),
    )) == 422


def test_duplicate_archive_member_identities_are_rejected():
    case = io.BytesIO()
    with zipfile.ZipFile(case, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<document/>")
        archive.writestr("word/Document.xml", "<document/>")
    assert parse_bytes("synthetic", "docx", case.getvalue(), Limits()).status == "CORRUPT"


def test_reparse_point_metadata_is_rejected(monkeypatch):
    import stat
    from types import SimpleNamespace

    from rag_chatbot.document_input import assert_plain

    linked = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=1024)
    monkeypatch.setattr(Path, "lstat", lambda self: linked)
    with pytest.raises(ValueError, match="Linked paths"):
        assert_plain(Path("synthetic-link"))


def test_reviewed_snapshot_bytes_are_compared_to_the_pinned_digest(tmp_path):
    from hashlib import sha256

    from rag_chatbot.model_inventory import verify_artifacts

    path = tmp_path / "tokenizer.json"
    expected = b'{"name":"reviewed"}'
    inventory = {path.name: (len(expected), sha256(expected).hexdigest())}
    path.write_bytes(expected)
    assert verify_artifacts(tmp_path, inventory) == tmp_path.resolve()
    path.write_bytes(b'{"name":"changed!"}')
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_artifacts(tmp_path, inventory)
