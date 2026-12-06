"""Verified persistent local GGUF inference worker over pinned llama.cpp b13019.

This backend runs inside the existing spawn-isolated ModelWorker with
kernel-enforced libseccomp network denial (deny_worker_network) and OS pipes.
No network socket or local HTTP server is opened.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

LLAMA_CPP_RELEASE = {
    "repo": "ggml-org/llama.cpp",
    "tag": "b13019",
    "asset": "llama-b13019-bin-ubuntu-x64.tar.gz",
    "size_bytes": 23809332,
    "sha256": "f9f088c9ec75e5a6efbd601edaabba8007d047ceba416d02200c9d02c5812c16",
}

# Exact pinned shared libraries required for CPU-only inference (no RPC library loaded).
PINNED_RUNTIME_FILES: dict[str, tuple[int, str]] = {
    "libggml-base.so.1.2.0": (951992, "5279ebccfee189b3bcde1247c3880c5c47eb0aa7c44c0a3f9376deaabb1d8841"),
    "libggml.so.1.2.0": (51040, "cfe565e41d23150d9ca766e40f915d1d6e0d8c45bce154ca53a2028dd39c8583"),
    "libllama.so.1.1.1": (6054680, "ddbedff565dec457581147c47c793d0d35197eb053850a6e0546a1518238e54b"),
    "libggml-cpu-x64.so": (998272, "7a2ead467710ed227b6120df270aa5928e487dfd53545c38e15cf1e6a135f201"),
    "libggml-cpu-sse42.so": (998264, "69ab68c2d2bb4402e585315ed76eaf901bd8427c99f3dbad303a5171981911ef"),
    "libggml-cpu-sandybridge.so": (1390504, "f56a87a7e364c1c212717170f692ebbe67bf496e4480397b06d4a664ed6fe24e"),
    "libggml-cpu-ivybridge.so": (1421376, "f8c5c3aea3ec8ce3bf0526caa83c17f93f7245d496cd5753a0e86ef53e2f3645"),
    "libggml-cpu-haswell.so": (1485752, "19b3d7ebf31cfb525792c4f7716d41300fb5c30587aaecf321716867907f7051"),
    "libggml-cpu-skylakex.so": (1640576, "9630213a99658ab7b0d220075cbb374ef291bef0a475ead3dfb376940db9caee"),
    "libggml-cpu-cannonlake.so": (1640576, "1b94070f092e4655ff905dd3417ec4623e9af4277a25021d697d50ab401c1400"),
    "libggml-cpu-cascadelake.so": (1660760, "ea10b5e2c757b4565ae070423488a627259c29ecb45f288293942f8d804097bf"),
    "libggml-cpu-cooperlake.so": (1660832, "33f058a496f34135b578a1664561e6ab980874f14b3882e29369ae2c67615904"),
    "libggml-cpu-icelake.so": (1660760, "b4e536ca2cf75e192a5dd6ff1114bd01422b458a35d06ea2a580ad03a356f7c1"),
    "libggml-cpu-alderlake.so": (1481656, "cb82f48dfd03a9fcf434ed798a20aeb98e1429a34e28762db9d45f114e1680d3"),
    "libggml-cpu-sapphirerapids.so": (1923040, "ffd6ab5657d05ebc7ea6bd45bf67b5b191f18745e18ef9bb179326cefe8598a8"),
    "libggml-cpu-piledriver.so": (1417248, "41aa766d0e90f91fa996a41ec57160090c4340b0ad9427a12252058773b3afe8"),
    "libggml-cpu-zen4.so": (1660832, "0cd1a73f92eb164763fcaf4269bc8c89d1200e3c22a0502a3fc7e72b9107f14a"),
}

PINNED_RUNTIME_SYMLINKS: dict[str, str] = {
    "libggml-base.so.1": "libggml-base.so.1.2.0",
    "libggml-base.so": "libggml-base.so.1",
    "libggml.so.1": "libggml.so.1.2.0",
    "libggml.so": "libggml.so.1",
    "libllama.so.1": "libllama.so.1.1.1",
    "libllama.so": "libllama.so.1",
}

ALLOWED_GGUF_MODELS: dict[str, dict[str, Any]] = {
    "qwen3-4b-q4_k_m": {
        "model_id": "Qwen/Qwen3-4B-GGUF",
        "revision": "bc640142c66e1fdd12af0bd68f40445458f3869b",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "license": "apache-2.0",
        "quantization": "Q4_K_M",
        "size_bytes": 2497280256,
        "sha256": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        "min_ram_headroom_bytes": int(3.0 * 1024**3),
    },
    "qwen3-1.7b-q8_0": {
        "model_id": "Qwen/Qwen3-1.7B-GGUF",
        "revision": "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
        "filename": "Qwen3-1.7B-Q8_0.gguf",
        "license": "apache-2.0",
        "quantization": "Q8_0",
        "size_bytes": 1834426016,
        "sha256": "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
        "min_ram_headroom_bytes": int(2.0 * 1024**3),
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_stage_extract_tar(tarball: Path, destination_parent: Path, expected_subdir: str) -> Path:
    """Safely extract a verified tar.gz into clean staging and publish atomically.

    Rejects path traversal, duplicate/conflicting entries, hardlinks, devices,
    FIFOs, and escaping symlinks before writing any file.
    """
    parent = destination_parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".llama-stage-", dir=parent))
    try:
        with tarfile.open(tarball, "r:gz") as tf:
            members = tf.getmembers()
            seen_names: set[str] = set()
            for member in members:
                rel = Path(member.name)
                norm_name = rel.as_posix()
                if norm_name in seen_names:
                    raise ValueError(f"Duplicate or conflicting tar entry: {member.name}")
                seen_names.add(norm_name)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe tar member path: {member.name}")
                target = (staging / rel).resolve()
                if not target.is_relative_to(staging):
                    raise ValueError(f"Tar member escapes staging directory: {member.name}")
                if member.islnk() or member.isdev() or member.isfifo():
                    raise ValueError(f"Unsupported tar member type: {member.name}")
                if member.issym():
                    link_path = Path(member.linkname)
                    if link_path.is_absolute() or ".." in link_path.parts:
                        raise ValueError(f"Unsafe symlink target in tar: {member.name} -> {member.linkname}")
                    resolved_link = (target.parent / link_path).resolve()
                    if not resolved_link.is_relative_to(staging):
                        raise ValueError(f"Symlink escapes staging directory: {member.name} -> {member.linkname}")
                elif not (member.isdir() or member.isfile()):
                    raise ValueError(f"Unsupported tar entry: {member.name}")

            symlinks: list[tuple[Path, str]] = []
            for member in members:
                target = (staging / Path(member.name)).resolve()
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        raise ValueError(f"Unreadable regular tar member: {member.name}")
                    with src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.chmod(target, 0o755 if (member.mode & 0o111) else 0o644)
                elif member.issym():
                    symlinks.append((target, member.linkname))
            for target, linkname in symlinks:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(linkname, target)

        staged_root = staging / expected_subdir
        if not staged_root.is_dir():
            raise ValueError(f"Expected runtime directory missing from archive: {expected_subdir}")
        # Validate staged tree before publication
        verify_runtime_tree(staged_root, allow_extra_archive_binaries=True)
        final_dir = parent / expected_subdir
        if final_dir.exists():
            backup = parent / f".old-{expected_subdir}-{os.getpid()}"
            os.replace(final_dir, backup)
            try:
                os.replace(staged_root, final_dir)
            except BaseException:
                os.replace(backup, final_dir)
                raise
            finally:
                shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(staged_root, final_dir)
        return final_dir
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def verify_runtime_tree(runtime_dir: Path, *, allow_extra_archive_binaries: bool = False) -> Path:
    """Independently verify every pinned shared library and relative symlink in runtime_dir.

    Never trusts pre-existing extracted files merely because a cached archive matched.
    """
    root = Path(runtime_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"GGUF runtime directory missing: {root}")
    for fname, (exp_size, exp_sha) in PINNED_RUNTIME_FILES.items():
        fpath = root / fname
        if not fpath.is_file() or fpath.is_symlink():
            raise ValueError(f"Missing or non-regular required runtime library: {fname}")
        if fpath.stat().st_size != exp_size:
            raise ValueError(f"Runtime library size mismatch for {fname}")
        if sha256_file(fpath) != exp_sha:
            raise ValueError(f"Runtime library SHA-256 mismatch for {fname}")
    for sym_name, exp_target in PINNED_RUNTIME_SYMLINKS.items():
        spath = root / sym_name
        if not spath.is_symlink():
            raise ValueError(f"Missing required runtime symlink: {sym_name}")
        actual_target = os.readlink(spath)
        if actual_target != exp_target:
            raise ValueError(f"Unexpected runtime symlink target for {sym_name}: {actual_target}")
        resolved = spath.resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(f"Runtime symlink escapes root or dangling: {sym_name}")
    if not allow_extra_archive_binaries:
        # Ensure no unexpected .so files were injected into the runtime directory
        for child in root.iterdir():
            if ".so" in child.name and child.name not in PINNED_RUNTIME_FILES and child.name not in PINNED_RUNTIME_SYMLINKS:
                # Allow official b13019 companion shared libs from archive ONLY if they are not unknown rogue libs
                if not child.name.startswith(("libllama-", "libmtmd", "libggml-rpc")):
                    raise ValueError(f"Unexpected shared library in runtime directory: {child.name}")
    return root


def verify_gguf_artifact(model_path: Path, model_key: str) -> tuple[Path, dict[str, Any]]:
    """Verify a local GGUF artifact against the closed allowed inventory."""
    if model_key not in ALLOWED_GGUF_MODELS:
        raise ValueError(f"Model key not in approved GGUF inventory: {model_key}")
    spec = ALLOWED_GGUF_MODELS[model_key]
    target = Path(model_path).resolve()
    if not target.is_file() or target.is_symlink():
        raise FileNotFoundError(f"GGUF artifact missing or symlink: {target}")
    if target.name != spec["filename"]:
        raise ValueError(f"GGUF filename mismatch: expected {spec['filename']}, got {target.name}")
    if target.stat().st_size != spec["size_bytes"]:
        raise ValueError(f"GGUF byte size mismatch for {model_key}")
    if sha256_file(target) != spec["sha256"]:
        raise ValueError(f"GGUF SHA-256 mismatch for {model_key}")
    return target, spec


def _memory_headroom_bytes() -> int:
    limits: list[int] = []
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
    try:
        cap = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if cap != "max":
            limits.append(int(cap) - int(Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8")))
    except FileNotFoundError:
        pass
    return min(limits, default=0)


def format_qwen3_chatml(messages: list[dict[str, str]]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def _select_verified_cpu_backend(runtime_dir: Path) -> Path:
    """Select the highest compatible pinned CPU backend without ever loading libggml-rpc.so."""
    flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                break
    if {"avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni"}.issubset(flags):
        cand = runtime_dir / "libggml-cpu-cascadelake.so"
        if cand.is_file():
            return cand
    if {"avx2", "fma", "f16c", "bmi2"}.issubset(flags):
        cand = runtime_dir / "libggml-cpu-haswell.so"
        if cand.is_file():
            return cand
    if "sse4_2" in flags:
        cand = runtime_dir / "libggml-cpu-sse42.so"
        if cand.is_file():
            return cand
    return runtime_dir / "libggml-cpu-x64.so"


# Exact C ABI structures matching ggml-org/llama.cpp tag b13019 include/llama.h
class _LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
    ]


class _LlamaContextParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("ctx_type", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("moe_cache_size", ctypes.c_size_t),
        ("moe_cache_cpu_share", ctypes.c_float),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
        ("ctx_other", ctypes.c_void_p),
    ]


class _LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class _LlamaSamplerChainParams(ctypes.Structure):
    _fields_ = [("no_perf", ctypes.c_bool)]


class LocalGGUFGeneration:
    """Persistent in-process llama.cpp worker factory designed for ModelWorker + libseccomp."""

    def __init__(
        self,
        runtime_dir: str | Path,
        model_path: str | Path,
        model_key: str,
        settings: Any,
        *,
        threads: int = 2,
        repack: bool = True,
        enabled: bool = False,
    ):
        if not enabled:
            raise ValueError("Local GGUF generation must be explicitly enabled")
        if sys.platform != "linux":
            raise RuntimeError("The pinned local GGUF runtime requires Linux")
        if resource is None:
            raise RuntimeError("POSIX resource tracking is unavailable")

        start = perf_counter()
        # Scrub credentials and proxy variables inside the dedicated worker process
        for key in tuple(os.environ):
            if key not in {"LANG", "LC_ALL", "PATH"}:
                del os.environ[key]
        os.environ.update(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))

        verified_runtime = verify_runtime_tree(Path(runtime_dir))
        verified_model, model_spec = verify_gguf_artifact(Path(model_path), model_key)

        if _memory_headroom_bytes() < model_spec["min_ram_headroom_bytes"]:
            raise RuntimeError("Insufficient available RAM headroom for local GGUF generation")

        # Load verified shared libraries in dependency order (NEVER load libggml-rpc.so)
        ctypes.CDLL(str(verified_runtime / "libggml-base.so.1"), mode=ctypes.RTLD_GLOBAL)
        self._ggml = ctypes.CDLL(str(verified_runtime / "libggml.so.1"), mode=ctypes.RTLD_GLOBAL)
        self._llama = ctypes.CDLL(str(verified_runtime / "libllama.so.1"), mode=ctypes.RTLD_GLOBAL)

        self._bind_api()
        self._log_cb = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)(lambda *_a: None)
        self._llama.llama_log_set(self._log_cb, None)

        cpu_lib = _select_verified_cpu_backend(verified_runtime)
        if not self._ggml.ggml_backend_load(str(cpu_lib).encode("utf-8")):
            raise RuntimeError(f"Failed to load verified CPU backend: {cpu_lib.name}")
        self._llama.llama_backend_init()

        mparams = self._llama.llama_model_default_params()
        mparams.n_gpu_layers = 0
        mparams.use_extra_bufts = bool(repack)
        mparams.check_tensors = False

        self._model = self._llama.llama_model_load_from_file(str(verified_model).encode("utf-8"), mparams)
        if not self._model:
            raise RuntimeError("llama_model_load_from_file failed")

        self._vocab = self._llama.llama_model_get_vocab(self._model)
        cparams = self._llama.llama_context_default_params()
        cparams.n_ctx = int(settings.context_tokens)
        cparams.n_batch = 512
        cparams.n_ubatch = 512
        cparams.n_seq_max = 1
        cparams.n_threads = int(threads)
        cparams.n_threads_batch = int(threads)
        cparams.offload_kqv = False
        cparams.no_perf = True

        self._ctx = self._llama.llama_init_from_model(self._model, cparams)
        if not self._ctx:
            self._llama.llama_model_free(self._model)
            self._model = None
            raise RuntimeError("llama_init_from_model failed")

        sparams = self._llama.llama_sampler_chain_default_params()
        sparams.no_perf = True
        self._sampler = self._llama.llama_sampler_chain_init(sparams)
        self._llama.llama_sampler_chain_add(self._sampler, self._llama.llama_sampler_init_greedy())

        self.spec = settings
        self.model_spec = model_spec
        self.threads = int(threads)
        self.repack = bool(repack)
        self.loading_ms = round((perf_counter() - start) * 1000, 2)
        self.weight_bytes = model_spec["size_bytes"]
        self.runtime = {
            "backend": "llama.cpp-ctypes-persistent",
            "release": LLAMA_CPP_RELEASE["tag"],
            "model_id": model_spec["model_id"],
            "revision": model_spec["revision"],
            "quantization": model_spec["quantization"],
            "threads": self.threads,
            "repack": self.repack,
            "context_tokens": int(settings.context_tokens),
            "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        }

    def _bind_api(self) -> None:
        g = self._ggml
        g.ggml_backend_load.argtypes = [ctypes.c_char_p]
        g.ggml_backend_load.restype = ctypes.c_void_p

        L = self._llama
        L.llama_log_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.llama_log_set.restype = None
        L.llama_backend_init.argtypes = []
        L.llama_backend_init.restype = None
        L.llama_backend_free.argtypes = []
        L.llama_backend_free.restype = None

        L.llama_model_default_params.argtypes = []
        L.llama_model_default_params.restype = _LlamaModelParams
        L.llama_context_default_params.argtypes = []
        L.llama_context_default_params.restype = _LlamaContextParams

        L.llama_model_load_from_file.argtypes = [ctypes.c_char_p, _LlamaModelParams]
        L.llama_model_load_from_file.restype = ctypes.c_void_p
        L.llama_model_free.argtypes = [ctypes.c_void_p]
        L.llama_model_free.restype = None

        L.llama_init_from_model.argtypes = [ctypes.c_void_p, _LlamaContextParams]
        L.llama_init_from_model.restype = ctypes.c_void_p
        L.llama_free.argtypes = [ctypes.c_void_p]
        L.llama_free.restype = None

        L.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
        L.llama_model_get_vocab.restype = ctypes.c_void_p
        L.llama_get_memory.argtypes = [ctypes.c_void_p]
        L.llama_get_memory.restype = ctypes.c_void_p
        L.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        L.llama_memory_clear.restype = None

        L.llama_tokenize.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
        ]
        L.llama_tokenize.restype = ctypes.c_int32
        L.llama_token_to_piece.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_bool,
        ]
        L.llama_token_to_piece.restype = ctypes.c_int32
        L.llama_vocab_is_eog.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.llama_vocab_is_eog.restype = ctypes.c_bool

        L.llama_batch_get_one.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        L.llama_batch_get_one.restype = _LlamaBatch
        L.llama_decode.argtypes = [ctypes.c_void_p, _LlamaBatch]
        L.llama_decode.restype = ctypes.c_int32

        L.llama_sampler_chain_default_params.argtypes = []
        L.llama_sampler_chain_default_params.restype = _LlamaSamplerChainParams
        L.llama_sampler_chain_init.argtypes = [_LlamaSamplerChainParams]
        L.llama_sampler_chain_init.restype = ctypes.c_void_p
        L.llama_sampler_chain_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.llama_sampler_chain_add.restype = None
        L.llama_sampler_init_greedy.argtypes = []
        L.llama_sampler_init_greedy.restype = ctypes.c_void_p
        L.llama_sampler_reset.argtypes = [ctypes.c_void_p]
        L.llama_sampler_reset.restype = None
        L.llama_sampler_sample.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        L.llama_sampler_sample.restype = ctypes.c_int32
        L.llama_sampler_free.argtypes = [ctypes.c_void_p]
        L.llama_sampler_free.restype = None

    def _tokenize(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        cap = max(64, len(raw) + 16)
        buf = (ctypes.c_int32 * cap)()
        n = self._llama.llama_tokenize(self._vocab, raw, len(raw), buf, cap, True, True)
        if n < 0:
            cap = -n + 8
            buf = (ctypes.c_int32 * cap)()
            n = self._llama.llama_tokenize(self._vocab, raw, len(raw), buf, cap, True, True)
        if n < 0:
            raise RuntimeError("llama_tokenize failed")
        return [int(buf[i]) for i in range(n)]

    def score(
        self,
        messages_or_question: list[dict[str, str]] | str,
        count_or_max_tokens: int | None = None,
        units: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int | None = None,
        deadline_seconds: float | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute one isolated greedy generation with full KV-cache reset before decoding."""
        if isinstance(messages_or_question, str):
            from .prompts import messages as prod_messages

            msgs = prod_messages(messages_or_question, int(count_or_max_tokens or 1), units or [])
            out_limit = int(max_tokens or self.spec.output_tokens)
        else:
            msgs = messages_or_question
            out_limit = int(max_tokens or count_or_max_tokens or self.spec.output_tokens)

        out_limit = min(out_limit, int(self.spec.output_tokens))
        cap_seconds = float(getattr(self.spec, "timeout_seconds", 60))
        if deadline_seconds is not None:
            cap_seconds = min(cap_seconds, float(deadline_seconds))
        if cap_seconds <= 0:
            raise TimeoutError("Generation exceeded total request deadline")
        deadline = perf_counter() + cap_seconds

        t_tok = perf_counter()
        prompt = format_qwen3_chatml(msgs)
        toks = self._tokenize(prompt)
        tok_ms = (perf_counter() - t_tok) * 1000.0
        n_in = len(toks)
        metrics: dict[str, Any] = {
            "input_tokens": n_in,
            "prompt_tokens": n_in,
            "context_tokens": int(self.spec.context_tokens),
            "tokenizer": "llama.cpp-gguf-vocab",
            "tokenization_ms": round(tok_ms, 2),
            "persistent_worker": True,
        }
        if n_in + out_limit > int(self.spec.context_tokens):
            return None, metrics | {"context_budget": True}

        # Strict cross-request isolation: completely clear KV memory and reset sampler
        mem = self._llama.llama_get_memory(self._ctx)
        self._llama.llama_memory_clear(mem, True)
        self._llama.llama_sampler_reset(self._sampler)

        # Prompt evaluation in bounded chunks (<= 512) with cooperative deadline check
        t_prompt = perf_counter()
        chunk_size = 512
        for offset in range(0, n_in, chunk_size):
            if perf_counter() > deadline:
                raise TimeoutError("Prompt evaluation exceeded cooperative deadline")
            chunk = toks[offset : offset + chunk_size]
            arr = (ctypes.c_int32 * len(chunk))(*chunk)
            batch = self._llama.llama_batch_get_one(arr, len(chunk))
            rc = self._llama.llama_decode(self._ctx, batch)
            if rc != 0:
                raise RuntimeError(f"llama_decode prompt failed with rc={rc}")
        prompt_ms = (perf_counter() - t_prompt) * 1000.0

        # Greedy decoding loop
        t_gen = perf_counter()
        pieces: list[bytes] = []
        piece_buf = ctypes.create_string_buffer(256)
        first_token_ms: float | None = None
        n_out = 0
        one_tok = (ctypes.c_int32 * 1)()

        for step in range(out_limit):
            if perf_counter() > deadline:
                raise TimeoutError("Generation exceeded cooperative deadline")
            tok_id = int(self._llama.llama_sampler_sample(self._sampler, self._ctx, -1))
            if step == 0:
                first_token_ms = (perf_counter() - t_gen) * 1000.0
            n_out += 1
            if self._llama.llama_vocab_is_eog(self._vocab, tok_id):
                break
            plen = self._llama.llama_token_to_piece(self._vocab, tok_id, piece_buf, 256, 0, False)
            if plen > 0:
                pieces.append(piece_buf.raw[:plen])
            # Early stop once a balanced single JSON object closes
            if b"}" in (pieces[-1] if pieces else b""):
                candidate_text = b"".join(pieces).decode("utf-8", errors="replace").strip()
                if candidate_text.startswith("{") and candidate_text.count("{") == candidate_text.count("}"):
                    break
            one_tok[0] = tok_id
            batch = self._llama.llama_batch_get_one(one_tok, 1)
            rc = self._llama.llama_decode(self._ctx, batch)
            if rc != 0:
                raise RuntimeError(f"llama_decode token step failed with rc={rc}")

        gen_ms = (perf_counter() - t_gen) * 1000.0
        text = b"".join(pieces).decode("utf-8", errors="replace").strip()
        if text.endswith("<|im_end|>"):
            text = text[: -len("<|im_end|>")].strip()

        return text, metrics | {
            "output_tokens": n_out,
            "prompt_eval_ms": round(prompt_ms, 2),
            "generation_ms": round(gen_ms, 2),
            "first_token_ms": round(first_token_ms, 2) if first_token_ms is not None else None,
            "tokens_per_second": round(n_out / (gen_ms / 1000.0), 2) if gen_ms > 0 else 0.0,
            "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        }

    def close(self) -> None:
        if getattr(self, "_sampler", None):
            self._llama.llama_sampler_free(self._sampler)
            self._sampler = None
        if getattr(self, "_ctx", None):
            self._llama.llama_free(self._ctx)
            self._ctx = None
        if getattr(self, "_model", None):
            self._llama.llama_model_free(self._model)
            self._model = None

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            return


def resolve_local_gguf_artifacts(root: Path, model_key: str) -> tuple[Path, Path, str]:
    """Resolve pinned local llama.cpp runtime tree and GGUF model path under .rag-models."""
    if model_key not in ALLOWED_GGUF_MODELS:
        raise ValueError(f"Model key is not in the approved GGUF inventory: {model_key}")
    models_root = (root / ".rag-models").resolve()
    if not models_root.is_dir():
        raise FileNotFoundError("Local .rag-models directory is missing")
    runtime_dir = (models_root / f"llama-cpp-{LLAMA_CPP_RELEASE['tag']}" / f"llama-{LLAMA_CPP_RELEASE['tag']}").resolve()
    if not runtime_dir.is_relative_to(models_root) or not runtime_dir.is_dir():
        raise FileNotFoundError(f"Pinned llama.cpp runtime directory missing: {runtime_dir.name}")
    model_path = (models_root / "gguf" / ALLOWED_GGUF_MODELS[model_key]["filename"]).resolve()
    if not model_path.is_relative_to(models_root) or not model_path.is_file():
        raise FileNotFoundError(f"Approved GGUF artifact missing: {model_path.name}")
    return runtime_dir, model_path, model_key

