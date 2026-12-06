# Experimental Local Inference Runtime (PART 10.1a)

## Scope and Isolation Boundary

Production grounded generation in `src/rag_chatbot/grounded/local_model.py` (`LocalGeneration`) remains **strictly unchanged** in PART 10.1a:

- Safetensors-only artifacts
- Authoritative SHA-256 verification before loading
- `trust_remote_code=False`
- `local_files_only=True`
- Persistent `ModelWorker` with kernel-enforced `libseccomp` network denial (`deny_worker_network`)

This document describes the **experimental, diagnostic-only** quantized CPU runtime used in `scripts/diagnostics/gguf_runtime.py` to evaluate `Qwen/Qwen3-1.7B-GGUF:Q8_0` (`M3`) and conditionally `Qwen/Qwen3-4B-GGUF:Q4_K_M` (`M4`) inside the constrained 7.8 GiB RAM cloud VM.

## Hardware Constraint Analysis

Measured host capabilities (`evidence/model-selection-part-10-1a/environment.json`):

- CPU: 2 vCPU Intel Xeon @ 2.30 GHz
- ISA flags: `avx`, `avx2`, `fma` (**no** `avx512_bf16`, **no** `amx_bf16`)
- Physical RAM: 7.8 GiB total (~7.3 GiB available); swap excluded from safe inference budgets
- GPU: none

Because `transformers` on AVX2-only CPUs casts BF16 weights to FP32, `Qwen/Qwen3-0.6B` already consumes ~4,764 MiB worker RSS. Full-precision `Qwen/Qwen3-1.7B` (~6.8 GiB FP32 weights + KV cache) fails the 1.5 GiB RAM headroom preflight gate and risks OOM/swap thrashing.

## Pinned Experimental Runtime and Official Artifacts

1. **Inference Engine:** `ggml-org/llama.cpp` official prebuilt Linux x64 CPU release:
   - Tag: `b13019`
   - Asset: `llama-b13019-bin-ubuntu-x64.tar.gz` (`23,809,332` bytes)
   - Verified SHA-256: `f9f088c9ec75e5a6efbd601edaabba8007d047ceba416d02200c9d02c5812c16`
   - Extracted under `.rag-models/llama-cpp-b13019/` (gitignored) with tar path-traversal validation.
2. **Official Quantized Model Artifacts (Apache-2.0, pinned revisions):**
   - `Qwen/Qwen3-1.7B-GGUF` (rev `90862c4b9d2787eaed51d12237eafdfe7c5f6077`), file `Qwen3-1.7B-Q8_0.gguf` (`1,834,426,016` bytes, LFS SHA-256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`).
   - Conditional `Qwen/Qwen3-4B-GGUF` (rev `bc640142c66e1fdd12af0bd68f40445458f3869b`), file `Qwen3-4B-Q4_K_M.gguf` (`2,497,280,256` bytes, LFS SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`).
   - Stored under `.rag-models/gguf/` (gitignored; `*.gguf` is prohibited by `scripts/check_repository_security.py`).

## Security Controls Preserved

- **No historical Hugging Face token** is used; all official Apache-2.0 artifacts are retrieved unauthenticated from official release/repository endpoints.
- **Full SHA-256 verification** is enforced before extraction or execution; mismatched files are deleted immediately.
- **Kernel-enforced network denial:** Every `llama-completion` subprocess installs `rag_chatbot.worker_isolation.deny_worker_network` via `preexec_fn`, blocking `socket`, `connect`, `bind`, `listen`, `accept`, `sendto`, `sendmsg`, and `io_uring` syscalls at the Linux kernel level.
- **Zero listening sockets:** Execution uses non-interactive `llama-completion` rather than an HTTP server.
- **Scrubbed environment & deterministic decoding:** `PATH=/usr/bin:/bin`, `LD_LIBRARY_PATH` restricted to the verified binary directory, `--temp 0 --top-k 1 --top-p 1 --repeat-penalty 1.0 -s 42`, `-c 2048`, `-n 256`, `-t 2`, hard subprocess timeout, and non-thinking Qwen3 ChatML framing (`<think>\n\n</think>\n\n`).

## Production Integration Note

If PART 10.1b adopts a quantized GGUF runtime for CPU-first production deployment, a separate architectural and security review must formalize GGUF artifact descriptors, SHA-256 pinning, and persistent worker IPC before replacing or extending `LocalGeneration`.
