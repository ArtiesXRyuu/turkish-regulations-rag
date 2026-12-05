# PART 10.1a — Controlled Model Selection & Task Formulation Decision

## Executive Summary

PART 10.1a evaluated whether the severe grounded-answer quality bottleneck observed in PHASE 04 could be resolved by task reformulation on `Qwen/Qwen3-0.6B` (`M0`, `M1`, `M2`) or by scaling to verified official quantized `Qwen/Qwen3-1.7B-GGUF:Q8_0` (`M3`) and `Qwen/Qwen3-4B-GGUF:Q4_K_M` (`M4`) on the frozen PART 10 `development` split (`40` answerable + `20` negative/adversarial questions, `SEED=20261205`).

### Key Empirical Findings

1. **Exact Baseline Reproduction (`M0`):** Re-running `Qwen/Qwen3-0.6B` with production `prod_messages()` reproduced `8/8` answerable and `4/4` negative PHASE 04 raw outputs character-for-character (`100%`).
2. **Identifier/Example-Anchoring Bias (`M1`):** Controlled paired permutations (`A`–`D`, `48` runs) proved that `Qwen3-0.6B`'s `E1` collapse was predominantly an **identifier/example-anchoring bias** (`A: 7/10 E1`, `B` reversed with `E1` last: `0/12` first-position yet `5/12 E1`, `C` neutral `S1..Sk` with `"S2"` example: `2/10 S1`). Removing the anchor did not rescue accuracy (`3/12 = 25.0%`).
3. **Task Reformulation Ceiling on `Qwen3-0.6B` (`M2`):** Across `M2-A` (per-requirement: `1/12`), `M2-B_oracle_top3` (`3/12`), `M2-B_retrieved_top3` (`8/12` inflated by `E1` rank-1 coincidence, `0/6` negative abstention), and `M2-C` (pointwise: `0/12` exact set due to universal `SUPPORTED` sycophancy, `0/6` negative abstention), task reformulation could not rescue `Qwen3-0.6B`. However, `M2-D` (standalone balanced polarity on gold evidence) achieved `6/7` (`85.7%`) yes/no accuracy (confirming PHASE 04's `0/7` was caused by `MA-02` single-example `"rule"` parroting), while failing `0/5` non-yes/no controls.
4. **Monotonic Scaling on `O3` and `O6` (`M3` & `M4`):**
   - `O3` (hard distractors, `40` answerable): `Qwen3-0.6B` `13/40` (`32.5%`) -> `Qwen3-1.7B:Q8_0` `20/40` (`50.0%`, McNemar `p=0.167`) -> **`Qwen3-4B:Q4_K_M` `26/40` (`65.0%`, McNemar `p=0.000977` vs 0.6B; `23/30 = 76.7%` single-evidence; `40/40 = 100%` valid JSON)**.
   - `O6` (`20` negatives): `Qwen3-0.6B` `0/20` (`0.0%`) -> `Qwen3-1.7B:Q8_0` `4/20` (`20.0%`) -> **`Qwen3-4B:Q4_K_M` `7/20` (`35.0%`, McNemar `p=0.0156` vs 0.6B)**, with `0/20` existing-verifier false positives across all models.
5. **Monolithic `O4` Bundle Regression Across All Models:** Passing multi-sentence scope bundles + cross-references + polarity jointly without decomposed `"parts"` degraded **every** model (`0.6B: 12/40`, `1.7B: 12/40`, `4B: 15/40`; `multi_evidence: 0/10` on all three). In `M3`/`M4` `O4`, polarity labels were largely accurate when isolated, but compound `polarity_correct` dropped to `1/7` because 5/7 yes/no items selected the wrong source under the cluttered bundle prompt.
6. **Persistent Existing-Verifier False Rejection (`O5` Audit):** The production verifier falsely rejected `84.6%–87.1%` of correct raw selections across all three models (`4B O3`: `26` correct -> only `4` accepted).

## Model Selection Decision

- **Baseline `Qwen/Qwen3-0.6B`:** **REJECTED** as sole grounded selector/abstainer.
- **Selected Target for PART 10.1b Development:** **`Qwen/Qwen3-4B-GGUF:Q4_K_M`** (`2.33 GiB` artifact, `2.75 GiB` measured peak RSS — lower than `0.6B` FP32's `4.65 GiB`), paired with **decoupled** Candidate B architecture (concise per-requirement selection -> deterministic post-selection scope expansion -> dedicated polarity -> independent hybrid verifier).
- **Lightweight CPU Fallback:** **`Qwen/Qwen3-1.7B-GGUF:Q8_0`** (`1.71 GiB` artifact, `2.04 GiB` peak RSS, `~1.9x` faster than 4B) if latency constraints dominate after decoupled architecture validation.
- **PART 10.1b Readiness Verdict:** **`CONDITIONAL`** (no single-pass model met all Section 24 quality objectives standalone, and 2-vCPU latency of `4B` at `65.6s` p50 exceeds the `8s` production p95 target; requires architectural decoupling in PART 10.1b and separate authorization before modifying production runtime/model descriptors).
- **Release Gate:** Remains **`BLOCKED`** (`P09-21`, `P09-27`, human review, Gradio CSP, document rights).
