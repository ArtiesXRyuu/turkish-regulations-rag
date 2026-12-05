# Oracle-Context Diagnostic Reproduction Guide (PHASE 04 & PART 10.1a)

## Purpose

This document describes how to verify and reproduce the preserved PHASE 04 Oracle-Context diagnostics (`O1`–`O6`) and the PART 10.1a controlled model-selection diagnostics (`M0`–`M4`) on the PART 10 `development` split (`60` questions: `40` answerable, `20` negative/adversarial).

The original PART 10 `locked-test` split is **not** used in these diagnostics and remains preserved unmodified.

## Preserved PHASE 04 Evidence

All 13 original PHASE 04 diagnostic evidence files and 3 sanitized runner scripts are preserved verbatim under:

- `evidence/oracle-diagnostics/phase-04/`
- `evidence/oracle-diagnostics/phase-04/manifest.json` (SHA-256 integrity manifest for all 16 files)
- `evidence/model-selection-part-10-1a/phase04-preservation-manifest.json`

Verification of preserved integrity is automated in `tests/unit/test_part_10_1a_diagnostics.py::test_phase04_preservation_manifest_integrity`.

## Prerequisites

1. Python 3.12 isolated virtual environment (`.venv`) with the repository's hash-locked dependencies installed.
2. Verified local snapshots under `.rag-models/` (gitignored):
   - `dbmdz/bert-base-turkish-cased` (`b6e1de16c983e0f2c70664591ea3f22810072608`, `part-06.7-bert.json`)
   - `Qwen/Qwen3-0.6B` (`c1899de289a04d12100db370d81485cdf75e47ca`, `part-07-qwen3-instruct.json`)
3. For `M3` / conditional `M4` experimental quantized evaluation, see `docs/experimental-local-inference.md`.

## Frozen Candidate Pool Policy

To guarantee paired apples-to-apples comparisons across prompts, task formulations, and models:

- Dataset split: `data/evaluation/part-10/development-questions.json` and `development-labels.json` (manifest SHA-256 verified before execution).
- Retrieval profile: `D-shallow` (`hybrid`, `normalized`, `expansion=True`, `dense_k=8`, `sparse_k=8`, `weights=(0.3, 0.7)`, `rrf_constant=60`, `rerank_mode="DISABLED"`, `final_k=6`, `evidence_policy="span-v3"`).
- Randomization seed: `SEED = 20261205`.
  - `O3` / `O4`: `gold_sources + 5 hard non-gold distractors`, shuffled with `random.Random(SEED + 1000 + idx)`.
  - `O6`: `5 hard non-gold distractors`, shuffled with `random.Random(SEED + 2000 + idx)`.

## Reproducing PART 10.1a Diagnostics

### 1. Pre-Experiment Preflight & Protocol Records

```bash
.venv/bin/python -I scripts/diagnostics/generate_preflight_records.py
```

### 2. Baseline `Qwen/Qwen3-0.6B` Diagnostics (`M0`, `M1`, `M2`)

```bash
.venv/bin/python -I scripts/diagnostics/run_qwen06b_experiments.py --stage m0
.venv/bin/python -I scripts/diagnostics/run_qwen06b_experiments.py --stage m1
.venv/bin/python -I scripts/diagnostics/run_qwen06b_experiments.py --stage m2-ab
.venv/bin/python -I scripts/diagnostics/run_qwen06b_experiments.py --stage m2-cd
```

### 3. Experimental `Qwen/Qwen3-1.7B-GGUF:Q8_0` (`M3`) and Conditional `Qwen/Qwen3-4B-GGUF:Q4_K_M` (`M4`)

```bash
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage setup-m3
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage smoke-m3
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m3-o3
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m3-o4
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m3-o6
```

If `M3` misses the Section 24 quality objectives and resource preflight passes:

```bash
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage setup-m4
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage smoke-m4
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m4-o3
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m4-o4
.venv/bin/python -I scripts/diagnostics/run_gguf_experiments.py --stage m4-o6
```

## Security and Integrity Checks

```bash
.venv/bin/python -I -m pytest -m "model_free and not os_isolation" --require-optional
.venv/bin/python -I scripts/check_repository_security.py --history
```
