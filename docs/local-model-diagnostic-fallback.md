# Local Linux Diagnostic Fallback Protocol (32 GiB RAM Workstation)

## Purpose

This runbook documents how a developer with a higher-memory Linux workstation (e.g., 32 GiB RAM, 4–8 CPU cores) can run full-precision Safetensors or larger quantized diagnostic evaluations offline if cloud VM resources are insufficient or when validating full-precision vs. quantized parity before PART 10.1b.

> **Important:** No experiments in PART 10.1a were executed on a local 32 GiB workstation. All measured PART 10.1a results were obtained in the documented 2-vCPU, 7.8 GiB RAM Linux cloud VM.

## Prerequisites

- Ubuntu/Debian Linux x86-64 with Python 3.12 and `libseccomp2`
- At least 16–32 GiB physical RAM (for full-precision `Qwen/Qwen3-1.7B` or `Qwen/Qwen3-4B` Safetensors in CPU `transformers`)
- Clean checkout of branch `part-10-1-model-selection`
- Isolated virtual environment (`.venv`) installed from the repository's hash-locked requirements

## Step-by-Step Offline Execution

1. **Verify repository integrity and baseline tests:**
   ```bash
   .venv/bin/python -I scripts/check_repository_security.py --history
   .venv/bin/python -I -m pytest -m "model_free and not os_isolation" --require-optional
   ```
2. **Generate host preflight records:**
   ```bash
   .venv/bin/python -I scripts/diagnostics/generate_preflight_records.py
   ```
   Confirm `evidence/model-selection-part-10-1a/model-resource-preflight.json` reports `safe_to_proceed: true` for the target model.
3. **Run experimental GGUF diagnostics (`M3` / `M4`):**
   ```bash
   .venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage setup-m3
   .venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage smoke-m3
   .venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m3-o3
   .venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m3-o4
   .venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m3-o6
   ```
4. **Optional full-precision Safetensors parity check (32 GiB RAM host only):**
   - Pin `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` in an offline local descriptor under `.rag-models/` (never committed to Git).
   - Verify SHA-256 of every `.safetensors` shard and tokenizer file before loading with `trust_remote_code=False`, `local_files_only=True`, and `network_denied=True`.
   - Compare `O3`, `O4`, and `O6` paired outcomes against `Qwen/Qwen3-1.7B-GGUF:Q8_0` to quantify any quantization delta.

## Artifact Hygiene Rules

- Never commit `.rag-models/`, `.venv/`, `*.gguf`, `*.safetensors`, or absolute home directory paths.
- Run `.venv/bin/python -I scripts/check_repository_security.py --history` before committing any evidence JSON/JSONL files.
