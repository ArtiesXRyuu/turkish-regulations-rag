import json
import time
from collections import Counter
from pathlib import Path

from rag_chatbot.grounded.local_model import LocalGeneration
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.model_worker import ModelWorker


def main():
    root = Path.cwd()
    mroot = root / ".rag-models"
    desc, checksum = read_json(mroot, Path("part-07-qwen3-instruct.json"), 131072)
    snap = mroot / f"{checksum}-snapshot"
    settings = Settings(timeout_seconds=60, load_seconds=90)

    t0 = time.perf_counter()
    with ModelWorker(LocalGeneration, snap, desc, settings, load_timeout=90, network_denied=True) as w:
        t_load = time.perf_counter() - t0
        print(f"Loaded Qwen3-0.6B in {t_load:.2f}s | worker_network_denied={w.network_denied} | runtime={w.runtime}", flush=True)
        units = [
            {"id": "E1", "text": "Kesin kayıt doğrulama formunu Öğrenci İşleri Dairesi teslim alır.", "scope": ["MADDE 1 — Görev"], "article": "1", "clause": None, "evidence": "candidate"},
            {"id": "E2", "text": "Geçici kayıt belgesi beş iş günü içinde sunulur.", "scope": ["MADDE 2 — Süre"], "article": "2", "clause": None, "evidence": "candidate"},
        ]
        t1 = time.perf_counter()
        txt, m = w.score("Kesin kayıt doğrulama formunu hangi birim teslim alır?", 1, units)
        t_gen = time.perf_counter() - t1
        print(f"Gen in {t_gen:.2f}s | out={txt!r} | metrics={m}", flush=True)

    qs = json.loads(Path("data/evaluation/part-10/development-questions.json").read_text())
    labs = json.loads(Path("data/evaluation/part-10/development-labels.json").read_text())
    print("Dev questions:", len(qs), "answerable:", sum(l["answerable"] for l in labs), "negative:", sum(not l["answerable"] for l in labs))
    print("Dev categories:", Counter((l["category"], l["answerable"]) for l in labs))
    print("Dev gold grade-2 counts:", Counter(len([e for e in l["evidence"] if e["grade"] == 2]) for l in labs if l["answerable"]))


if __name__ == "__main__":
    main()
