"""Bounded candidate scoring. Local pretrained execution is explicitly opt-in."""

import hashlib
import math
import os
import shutil
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Protocol

from .document_input import assert_plain, checked_root
from .embeddings import tokens


@dataclass(frozen=True, slots=True)
class RerankerSpec:
    mode: str
    model: str
    revision: str
    score_type: str
    max_candidates: int = 20
    max_chars: int = 4000
    timeout_seconds: float = 10.0
    device: str = "cpu"
    batch_size: int = 1
    max_tokens: int | None = None

    def __post_init__(self):
        if (self.mode not in {"TEST_DOUBLE", "PRETRAINED_MODEL"} or self.device != "cpu"
                or type(self.max_candidates) is not int or not 1 <= self.max_candidates <= 20
                or type(self.max_chars) is not int or not 1 <= self.max_chars <= 8000
                or self.batch_size != 1 or not 0 < self.timeout_seconds <= 60
                or (self.max_tokens is not None and not 1 <= self.max_tokens <= 512)):
            raise ValueError("Invalid reranker limits")


class Reranker(Protocol):
    spec: RerankerSpec

    def score(self, query: str, candidates: tuple[tuple[str, str], ...]) -> dict[str, float]: ...


class LexicalReranker:
    spec = RerankerSpec("TEST_DOUBLE", "lexical-overlap-test", "1", "unique_term_overlap")

    def score(self, query, candidates):
        query_terms = set(tokens(query))
        return {key: float(len(query_terms.intersection(tokens(text)))) for key, text in candidates}


def _available_memory():
    if os.name != "nt":
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        try:
            memory = Path("/proc/meminfo").read_text().splitlines()
            available = next(int(line.split()[1]) * 1024 for line in memory if line.startswith("MemAvailable:"))
            cgroup = Path("/sys/fs/cgroup")
            maximum = (cgroup / "memory.max").read_text().strip()
            if maximum != "max":
                current = int((cgroup / "memory.current").read_text())
                stats = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
                # Inference maps immutable snapshots. Count clean file pages
                # as reclaimable even when the kernel has kept them active.
                clean_cache = max(0, sum(int(stats.get(key, 0)) for key in ("active_file", "inactive_file"))
                                  - sum(int(stats.get(key, 0)) for key in ("file_dirty", "file_writeback", "shmem")))
                available = min(available, int(maximum) - current + clean_cache)
        except (OSError, ValueError, StopIteration):
            pass
        return available
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in (
                "total", "available", "total_page", "available_page", "total_virtual",
                "available_virtual", "available_extended")
        ]

    info = Status()
    info.length = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise OSError("Could not verify available physical memory")
    return info.available


class LocalBGEReranker:
    model_id = "BAAI/bge-reranker-v2-m3"
    revision = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    weight_hash = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"

    def __init__(self, root, descriptor, *, enabled=False):
        if (not enabled or descriptor["model"] != self.model_id or descriptor["revision"] != self.revision):
            raise ValueError("Explicit opt-in and approved reranker revision required")
        root = checked_root(root)
        if shutil.disk_usage(root).free < 1024**3:
            raise ValueError("Insufficient verified free disk for CPU reranking")
        if _available_memory() < 5 * 1024**3:
            raise ValueError("Insufficient verified available memory for CPU reranking")
        files = descriptor["files"]
        allowed = {"model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
                   "special_tokens_map.json", "sentencepiece.bpe.model"}
        mandatory = {"model.safetensors", "config.json", "tokenizer.json"}
        if (set(files) - allowed or not mandatory <= files.keys()
                or set(files) != {path.name for path in root.iterdir()}
                or files["model.safetensors"] != self.weight_hash):
            raise ValueError("Unapproved reranker snapshot inventory")
        total_bytes = 0
        for name, digest in sorted(files.items()):
            path = root / name
            size = assert_plain(path).st_size
            total_bytes += size
            if (not path.is_file() or total_bytes > 3 * 1024**3
                    or name != "model.safetensors" and size > 20_000_000):
                raise ValueError("Reranker artifact budget exceeded")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("Reranker file checksum mismatch")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.spec = RerankerSpec("PRETRAINED_MODEL", self.model_id, self.revision,
                                 "sequence_classification_logit", max_tokens=512)
        self.runtime = f"torch-{version('torch')}/transformers-{version('transformers')}"
        self.weight_bytes = total_bytes
        self.torch = torch
        started = perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False, token=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, use_safetensors=True, token=False
        ).to("cpu").eval()
        self.loading_ms = 1000 * (perf_counter() - started)

    def score(self, query, candidates):
        result = {}
        started = perf_counter()
        for key, passage in candidates:
            if perf_counter() - started > self.spec.timeout_seconds:
                raise TimeoutError("Reranker time budget exceeded")
            encoded = self.tokenizer(query, passage, truncation=False, return_tensors="pt")
            if encoded["input_ids"].shape[-1] > self.spec.max_tokens:
                raise ValueError("Candidate pair exceeds model token budget")
            with self.torch.inference_mode():
                logits = self.model(**encoded).logits
            if logits.numel() != 1:
                raise ValueError("Expected a single relevance logit")
            score = float(logits.item())
            if not math.isfinite(score):
                raise ValueError("Non-finite reranker relevance logit")
            result[key] = score
        return result


def rerank(query, candidate_ids, rows, reranker: Reranker | None, requested: int):
    if reranker is None or not candidate_ids:
        return candidate_ids, {}, "DISABLED" if reranker is None else "NO_CANDIDATES"
    spec = reranker.spec
    if type(requested) is not int or not 1 <= requested <= 20 or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Invalid reranking candidates")
    pool = candidate_ids[:min(spec.max_candidates, requested)]
    inputs = tuple((key, rows[key]["text"]) for key in pool)
    if any(len(query) + len(text) > spec.max_chars for _, text in inputs):
        return candidate_ids, {}, "FALLBACK_INPUT_LIMIT"
    try:
        started = perf_counter()
        scores = reranker.score(query, inputs)
        if perf_counter() - started > spec.timeout_seconds:
            raise TimeoutError("Reranker time budget exceeded")
        if not isinstance(scores, dict) or set(scores) != set(pool) or any(type(score) not in (int, float) or not math.isfinite(score)
                                          for score in scores.values()):
            return candidate_ids, {}, "FALLBACK_INVALID_SCORES"
    except TimeoutError:
        return candidate_ids, {}, "FALLBACK_TIMEOUT"
    except (ImportError, OSError, ValueError, RuntimeError):
        return candidate_ids, {}, "FALLBACK_UNAVAILABLE"
    # Stable ties retain the already deterministic fusion order.
    return (*sorted(pool, key=lambda key: -scores[key]), *candidate_ids[len(pool):]), scores, "APPLIED"
