"""Experimental isolated GGUF / llama.cpp runtime for PART 10.1a diagnostics.

This module is strictly experimental and isolated outside production src/rag_chatbot/.
Production LocalGeneration remains Safetensors-only with trust_remote_code=False.
All binaries and GGUF artifacts are stored under .rag-models/ (gitignored),
verified by authoritative SHA-256 digests before execution, and executed with
kernel-enforced libseccomp network denial (deny_worker_network).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

from rag_chatbot.worker_isolation import deny_worker_network

from .common import REPO_ROOT, check_resource_preflight, file_sha256

LLAMA_CPP_RELEASE = {
    "repo": "ggml-org/llama.cpp",
    "tag": "b13019",
    "asset": "llama-b13019-bin-ubuntu-x64.tar.gz",
    "url": "https://github.com/ggml-org/llama.cpp/releases/download/b13019/llama-b13019-bin-ubuntu-x64.tar.gz",
    "size_bytes": 23809332,
    "sha256": "f9f088c9ec75e5a6efbd601edaabba8007d047ceba416d02200c9d02c5812c16",
}

OFFICIAL_GGUF_CATALOG: dict[str, dict[str, Any]] = {
    "qwen3-1.7b-q8_0": {
        "model_id": "Qwen/Qwen3-1.7B-GGUF",
        "revision": "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
        "filename": "Qwen3-1.7B-Q8_0.gguf",
        "license": "apache-2.0",
        "quantization": "Q8_0",
        "size_bytes": 1834426016,
        "sha256": "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
        "estimated_peak_ram_bytes": int(2.4 * 1024**3),
        "url": (
            "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/"
            "90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf"
        ),
    },
    "qwen3-4b-q4_k_m": {
        "model_id": "Qwen/Qwen3-4B-GGUF",
        "revision": "bc640142c66e1fdd12af0bd68f40445458f3869b",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "license": "apache-2.0",
        "quantization": "Q4_K_M",
        "size_bytes": 2497280256,
        "sha256": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        "estimated_peak_ram_bytes": int(3.3 * 1024**3),
        "url": (
            "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/"
            "bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf"
        ),
    },
}


def _download_file(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "turkish-regulations-rag-diagnostic/0.9"})
    written = 0
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            written += len(chunk)
    tmp.replace(dest)
    return written


def _safe_extract_tar(tarball: Path, install_dir: Path) -> None:
    """Safely extract a SHA-256-verified tar.gz archive without tarfile.extractall().

    Enforces strict CWE-22 containment using Path.is_relative_to(), rejects
    hardlinks/devices/FIFOs, and allows only relative symlinks whose resolved
    targets remain strictly inside install_dir.
    """
    root = install_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball, "r:gz") as tf:
        members = tf.getmembers()
        # Pass 1: validate every member before writing anything to disk
        for member in members:
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe tar member path: {member.name}")
            target = (root / rel).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Tar member escapes destination: {member.name}")
            if member.islnk() or member.isdev() or member.isfifo():
                raise ValueError(f"Unsupported tar member type: {member.name}")
            if member.issym():
                link_target = Path(member.linkname)
                if link_target.is_absolute() or ".." in link_target.parts:
                    raise ValueError(f"Unsafe symlink target in tar: {member.name} -> {member.linkname}")
                resolved_link = (target.parent / link_target).resolve()
                if not resolved_link.is_relative_to(root):
                    raise ValueError(f"Symlink escapes destination: {member.name} -> {member.linkname}")
            elif not (member.isdir() or member.isfile()):
                raise ValueError(f"Unsupported tar entry: {member.name}")

        # Pass 2: extract directories and regular files first, then validated symlinks
        symlinks: list[tuple[Path, str]] = []
        for member in members:
            target = (root / Path(member.name)).resolve()
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise ValueError(f"Could not read regular tar member: {member.name}")
                with src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.chmod(target, 0o755 if (member.mode & 0o111) else 0o644)
            elif member.issym():
                symlinks.append((target, member.linkname))
        for target, linkname in symlinks:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            os.symlink(linkname, target)


def ensure_llama_cpp(models_root: Path | None = None) -> dict[str, Any]:
    """Download, SHA-256 verify, and extract official ggml-org/llama.cpp b13019."""
    root = models_root or (REPO_ROOT / ".rag-models")
    install_dir = root / f"llama-cpp-{LLAMA_CPP_RELEASE['tag']}"
    tarball = install_dir / LLAMA_CPP_RELEASE["asset"]
    bin_dir = install_dir / f"llama-{LLAMA_CPP_RELEASE['tag']}"
    downloaded_bytes = 0

    if not tarball.exists():
        downloaded_bytes = _download_file(LLAMA_CPP_RELEASE["url"], tarball)

    actual_size = tarball.stat().st_size
    actual_sha = file_sha256(tarball)
    if actual_size != LLAMA_CPP_RELEASE["size_bytes"] or actual_sha != LLAMA_CPP_RELEASE["sha256"]:
        tarball.unlink(missing_ok=True)
        raise ValueError(
            f"llama.cpp archive verification failed: size={actual_size} sha={actual_sha}"
        )

    if not (bin_dir / "llama-completion").exists() and not (bin_dir / "llama-cli").exists():
        _safe_extract_tar(tarball, install_dir)

    # Locate binary (llama-completion preferred for deterministic single-turn non-interactive runs)
    candidates = [
        bin_dir / "llama-completion",
        bin_dir / "llama-cli",
        install_dir / "llama-completion",
        install_dir / "llama-cli",
    ]
    exe = next((p for p in candidates if p.exists()), None)
    if exe is None:
        raise FileNotFoundError(f"Could not find llama-completion or llama-cli under {install_dir}")

    return {
        "repo": LLAMA_CPP_RELEASE["repo"],
        "tag": LLAMA_CPP_RELEASE["tag"],
        "asset": LLAMA_CPP_RELEASE["asset"],
        "sha256": actual_sha,
        "size_bytes": actual_size,
        "verified": True,
        "downloaded_bytes": downloaded_bytes,
        "executable": str(exe),
        "lib_dir": str(exe.parent),
    }


def ensure_gguf_model(
    key: str,
    *,
    cumulative_transfer_bytes: int,
    models_root: Path | None = None,
) -> dict[str, Any]:
    """Preflight, download, and SHA-256 verify an official GGUF model artifact."""
    if key not in OFFICIAL_GGUF_CATALOG:
        raise KeyError(f"Unknown GGUF key: {key}")
    entry = OFFICIAL_GGUF_CATALOG[key]
    root = models_root or (REPO_ROOT / ".rag-models")
    dest = root / "gguf" / entry["filename"]

    preflight = check_resource_preflight(
        artifact_bytes=0 if dest.exists() else entry["size_bytes"],
        estimated_peak_ram_bytes=entry["estimated_peak_ram_bytes"],
        cumulative_transfer_bytes=cumulative_transfer_bytes,
    )
    if not preflight["safe_to_proceed"]:
        raise RuntimeError(f"Resource preflight failed for {key}: {preflight}")

    downloaded_bytes = 0
    if not dest.exists():
        downloaded_bytes = _download_file(entry["url"], dest)

    actual_size = dest.stat().st_size
    actual_sha = file_sha256(dest)
    if actual_size != entry["size_bytes"] or actual_sha != entry["sha256"]:
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"GGUF artifact verification failed for {key}: size={actual_size} sha={actual_sha}"
        )

    return {
        "key": key,
        "model_id": entry["model_id"],
        "revision": entry["revision"],
        "filename": entry["filename"],
        "license": entry["license"],
        "quantization": entry["quantization"],
        "size_bytes": actual_size,
        "sha256": actual_sha,
        "verified": True,
        "downloaded_bytes": downloaded_bytes,
        "path": str(dest),
        "preflight": preflight,
    }


def format_qwen3_chatml(messages: list[dict[str, str]]) -> str:
    """Format Qwen3 ChatML prompt with non-thinking mode (empty <think> block)."""
    parts = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    # Qwen3 non-thinking assistant prefix (matches tokenizer enable_thinking=False)
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


class ExperimentalLlamaRunner:
    """Subprocess runner for llama.cpp with seccomp network denial and RSS tracking."""

    def __init__(
        self,
        executable: Path,
        lib_dir: Path,
        model_path: Path,
        *,
        threads: int = 2,
        context_tokens: int = 2048,
        max_output_tokens: int = 256,
        timeout_seconds: int = 60,
        network_denied: bool = True,
    ):
        self.executable = Path(executable)
        self.lib_dir = Path(lib_dir)
        self.model_path = Path(model_path)
        self.threads = threads
        self.context_tokens = context_tokens
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.network_denied = network_denied

    def _scrubbed_env(self) -> dict[str, str]:
        return {
            "PATH": "/usr/bin:/bin",
            "LD_LIBRARY_PATH": str(self.lib_dir),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "OMP_NUM_THREADS": str(self.threads),
        }

    def generate(self, messages: list[dict[str, str]]) -> tuple[str | None, dict[str, Any]]:
        prompt = format_qwen3_chatml(messages)
        cmd = [
            str(self.executable),
            "-m", str(self.model_path),
            "-p", prompt,
            "-c", str(self.context_tokens),
            "-n", str(self.max_output_tokens),
            "-t", str(self.threads),
            "-tb", str(self.threads),
            "--temp", "0",
            "--top-k", "1",
            "--top-p", "1",
            "--repeat-penalty", "1.0",
            "-s", "42",
            "--no-display-prompt",
            "-no-cnv",
            "--simple-io",
            "--no-repack",
        ]

        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._scrubbed_env(),
            preexec_fn=deny_worker_network if self.network_denied else None,
        )
        timed_out = False
        stdout_b = b""
        stderr_b = b""
        peak_rss_mib = None
        try:
            stdout_b, stderr_b = proc.communicate(timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            stdout_b, stderr_b = proc.communicate()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        stderr_text = stderr_b.decode("utf-8", errors="replace")
        stdout_text = stdout_b.decode("utf-8", errors="replace").strip()
        # Strip trailing stop token if echoed
        if stdout_text.endswith("<|im_end|>"):
            stdout_text = stdout_text[: -len("<|im_end|>")].strip()
        if stdout_text.endswith("[end of text]"):
            stdout_text = stdout_text[: -len("[end of text]")].strip()

        peak_rss_mib = (
            round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 2)
            if resource is not None
            else None
        )
        metrics: dict[str, Any] = {
            "elapsed_ms": round(elapsed_ms, 2),
            "returncode": proc.returncode,
            "timed_out": timed_out,
            "network_denied": self.network_denied,
            "peak_rss_mib": peak_rss_mib,
        }
        # Parse llama.cpp timing lines from stderr
        m_load = re.search(r"load time\s*=\s*([0-9.]+)\s*ms", stderr_text)
        m_prompt = re.search(
            r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*([0-9.]+)\s*tokens per second\)",
            stderr_text,
        )
        m_eval = re.search(
            r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*([0-9.]+)\s*tokens per second\)",
            stderr_text,
        )
        if m_load:
            metrics["load_ms"] = round(float(m_load.group(1)), 2)
        if m_prompt:
            metrics["prompt_eval_ms"] = round(float(m_prompt.group(1)), 2)
            metrics["input_tokens"] = int(m_prompt.group(2))
            metrics["prompt_tps"] = round(float(m_prompt.group(3)), 2)
        if m_eval:
            metrics["generation_ms"] = round(float(m_eval.group(1)), 2)
            metrics["output_tokens"] = int(m_eval.group(2))
            metrics["tokens_per_second"] = round(float(m_eval.group(3)), 2)

        if timed_out:
            return None, metrics | {"error": "TimeoutExpired"}
        if proc.returncode != 0:
            return None, metrics | {"error": f"ExitCode_{proc.returncode}", "stderr_tail": stderr_text[-400:]}
        return stdout_text, metrics
