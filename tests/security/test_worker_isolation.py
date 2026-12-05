"""Prove the enforced Linux worker rule using an authorized loopback listener."""

import errno
import socket
import sys

import pytest

from rag_chatbot.grounded.settings import Settings
from rag_chatbot.model_worker import ModelWorker

pytestmark = [pytest.mark.linux, pytest.mark.network, pytest.mark.os_isolation,
              pytest.mark.skipif(sys.platform != "linux", reason="Linux seccomp verification")]


class LoopbackProbe:
    def __init__(self, *, enabled):
        self.spec = Settings()

    def score(self, address):
        try:
            with socket.create_connection(address, timeout=1):
                return 0
        except OSError as error:
            return error.errno


def test_configured_worker_cannot_reach_an_otherwise_reachable_listener():
    with socket.socket(socket.AF_INET) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(1)
        address = listener.getsockname()
        with ModelWorker(LoopbackProbe, load_timeout=5) as ordinary:
            assert ordinary.score(address) == 0
        accepted, _ = listener.accept()
        accepted.close()
        with ModelWorker(LoopbackProbe, load_timeout=5, network_denied=True) as restricted:
            assert restricted.network_denied is True
            assert restricted.score(address) == errno.EPERM


def test_required_policy_never_falls_back_to_an_unrestricted_worker(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from rag_chatbot.grounded import service
    from rag_chatbot.worker_isolation import IsolationUnavailable

    def unavailable(*args, **kwargs):
        assert kwargs["network_denied"] is True
        raise IsolationUnavailable("Synthetic policy availability failure")

    index = SimpleNamespace(rows=("synthetic",))
    profile = SimpleNamespace(rerank_mode="DISABLED", semantic_policy=SimpleNamespace(require_nli=False))
    monkeypatch.setattr(service, "prepare_engine", lambda *args: (SimpleNamespace(index=index), profile, {}, (), "hash"))
    monkeypatch.setattr(service, "_snapshot", lambda *args: (tmp_path, {}))
    monkeypatch.setattr(service, "ModelWorker", unavailable)
    with service.AnswerService(tmp_path, Settings(), "LOCAL_PRETRAINED") as app:
        app.start(service.RETRIEVAL_CONFIG, "faiss", "approved.json", None, network_denied=True)
        assert app.qa is None
        assert app.answer("Sentetik soru?")["reason"] == "WORKER_ISOLATION_UNAVAILABLE"
