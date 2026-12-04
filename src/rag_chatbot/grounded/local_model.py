"""Verified CPU inference inside the existing hard-deadline model worker."""

import hashlib
import os
import resource
import stat
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from ..document_input import assert_plain, checked_root
from .inventory import FILES, MODEL, REVISION
from .prompts import messages


def verify_snapshot(root, descriptor):
    expected = {"spec": MODEL["spec"], "license": MODEL["license"],
                "files": {name: digest for name, (_, digest) in FILES.items()}}
    if descriptor != expected:
        raise ValueError("Descriptor does not match the reviewed generation model and revision")
    root = checked_root(root)
    if set(FILES) != {entry.name for entry in root.iterdir()}:
        raise ValueError("Incomplete or unexpected generation model inventory")
    for name, (size, digest) in FILES.items():
        path = root / name
        info = assert_plain(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError("Unexpected model artifact size")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Model artifact hash mismatch")
    return root


def _headroom():
    limits = []
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            limits.append(int(line.split()[1]) * 1024)
    try:
        cap = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if cap != "max":
            limits.append(int(cap) - int(Path("/sys/fs/cgroup/memory.current").read_text()))
    except FileNotFoundError:
        pass
    return min(limits, default=0)


class LocalGeneration:
    def __init__(self, root, descriptor, settings, *, enabled=False):
        if not enabled:
            raise ValueError("Local generation must be explicitly enabled")
        start = perf_counter()
        root = verify_snapshot(root, descriptor)
        # Strip credentials and proxy configuration from the dedicated worker.
        for key in tuple(os.environ):
            if key not in {"LANG", "LC_ALL", "PATH", "SYSTEMROOT"}:
                del os.environ[key]
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        if version("transformers") != "5.25.0" or version("torch") != "2.15.0+cpu":
            raise RuntimeError("Generation runtime differs from the pinned CPU environment")
        cpu_flags = Path("/proc/cpuinfo").read_text().split()
        use_bf16 = "avx512_bf16" in cpu_flags or "amx_bf16" in cpu_flags
        if _headroom() < (3 if use_bf16 else 5) * 1024**3:
            raise RuntimeError("Insufficient memory for local generation")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        self.torch, self.spec = torch, settings
        shared = {"local_files_only": True, "trust_remote_code": False, "token": False}
        self.tokenizer = AutoTokenizer.from_pretrained(root, **shared)
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(root, use_safetensors=True, dtype=dtype, **shared).eval()
        self.decoding = GenerationConfig(
            do_sample=False, eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id, max_new_tokens=settings.output_tokens,
            temperature=1.0, top_p=1.0, top_k=50,
        )
        self.special = frozenset(self.tokenizer.all_special_ids)
        self.end = frozenset(self.decoding.eos_token_id if isinstance(self.decoding.eos_token_id, list)
                             else (self.decoding.eos_token_id,))
        self.loading_ms = (perf_counter() - start) * 1000
        self.weight_bytes = FILES["model.safetensors"][0]
        self.runtime = {"device": "cpu", "dtype": str(dtype), "revision": REVISION, "threads": 2,
                        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}

    def score(self, question, count, units):
        start = perf_counter()
        inputs = self.tokenizer.apply_chat_template(
            messages(question, count, units), tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt", return_dict=True,
        )
        input_tokens = inputs["input_ids"].shape[-1]
        metrics = {"input_tokens": input_tokens, "tokenization_ms": (perf_counter() - start) * 1000}
        if input_tokens + self.spec.output_tokens > self.spec.context_tokens:
            return None, metrics | {"context_budget": True}
        first = []

        class FirstToken:
            def put(self, _token):
                if len(first) < 2:
                    first.append(perf_counter())

            def end(self):
                pass

        started = perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, generation_config=self.decoding, streamer=FirstToken())
        elapsed = perf_counter() - started
        ids = output[0, input_tokens:].tolist()
        malformed = any(token in self.special for token in ids[:-1]) or not ids or ids[-1] not in self.end
        text = "" if malformed else self.tokenizer.decode(ids[:-1], skip_special_tokens=False)
        return text, metrics | {
            "output_tokens": len(ids), "generation_ms": elapsed * 1000,
            "first_token_ms": (first[1] - started) * 1000 if len(first) == 2 else None,
            "tokens_per_second": len(ids) / elapsed,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        }
