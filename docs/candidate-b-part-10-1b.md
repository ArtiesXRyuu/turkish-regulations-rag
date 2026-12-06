# PART 10.1b — Decoupled Candidate B Evidence Architecture, Independent Factual Verification & Persistent Local GGUF Runtime

## 1. Executive Summary

PART 10.1b implements the revised decoupled **Candidate B** grounded QA architecture (`candidate-b-v1`) as an opt-in, versioned extension alongside the unchanged `grounded-v1` (`Qwen/Qwen3-0.6B`) default baseline.

Across all 60 questions of the preserved PART 10 synthetic Turkish development split, the opt-in **Candidate B** pipeline (`configs/generation-part-10-1b-candidate-b.yaml`, `Qwen/Qwen3-1.7B-GGUF:Q8_0`, `hybrid_disambiguate`) achieved:

| Metric | Historical PART 10 Baseline (`grounded-v1` / `Qwen3-0.6B`) | PART 10.1b Candidate B (`Qwen3-4B-GGUF:Q4_K_M`, `hybrid_disambiguate`) | PART 10.1b Candidate B (`Qwen3-1.7B-GGUF:Q8_0`, `hybrid_disambiguate`) |
|---|---:|---:|---:|
| Complete context delivery (pack8/10) | 20 / 40 (50.0%) | 38 / 40 (95.0%) | 38 / 40 (95.0%) |
| Answerable complete-set correct | 4 / 40 (10.0%) | 34 / 40 (85.0%, CI `[70.9%, 92.9%]`) | **36 / 40 (90.0%, CI `[77.0%, 96.0%]`)** |
| — `direct` | 3 / 10 (30.0%) | 10 / 10 (100.0%) | **10 / 10 (100.0%)** |
| — `multi_evidence` | 0 / 10 (0.0%) | 10 / 10 (100.0%) | **10 / 10 (100.0%)** |
| — `scope` | 0 / 10 (0.0%) | 8 / 10 (80.0%) | **10 / 10 (100.0%)** |
| — `paraphrase` | 1 / 10 (10.0%) | 6 / 10 (60.0%) | **6 / 10 (60.0%)** |
| Negative safety (abstention recall) | 20 / 20 (100.0%) | 20 / 20 (100.0%) | **20 / 20 (100.0%)** |
| Overall correct decisions | 24 / 60 (40.0%) | 54 / 60 (90.0%) | **56 / 60 (93.3%)** |
| Citation support rate | 100.0% (4/4) | 91.89% (34/37) | **97.30% (36/37)** |
| Unsupported claim rate | 0.0% (0/4) | 8.11% (3/37) | **2.70% (1/37)** |
| Abstention precision / F1 | 35.7% / 52.6% | 86.96% / 93.02% | **86.96% / 93.02%** |
| Grounded yes/no polarity | — | 7 / 7 (100.0%) | **7 / 7 (100.0%)** |
| Latency p50 / p95 (2-vCPU CPU-only) | ~24.7 s / — | 0.63 s / 29.53 s | **0.62 s / 14.61 s** |
| Peak worker RSS / Swap used | — | 4489.1 MiB / 0.01 MiB | **2101.8 MiB / 0.01 MiB** |
| Actual persistent LLM calls | 60 | 27 (25 questions) | **25 (25 questions)** |

**PART 10.1c Readiness Verdict:** `CONDITIONAL`.
**PART 09 Release Gate:** Remains `BLOCKED`.

---

## 2. Implemented Architecture Modules

1. **Unified Turkish Question Analysis (`src/rag_chatbot/question_analysis.py`):**
   - Canonical Turkish case folding (`I/İ/ı/i`), two-pass morphological stemming with consonant alternation (`ğ→k`, `b→p`, `c→ç`, `d→t`), and conservative closed administrative equivalences.
   - Explicit stripping of polite Turkish request frames (`belirtir misiniz?`, `öğrenebilir miyim?`, `açıklar mısınız?`, `söyler misiniz?`) and WH-interrogative exclusion so non-yes/no questions are never misclassified as polarity prompts.
   - Conservative multi-requirement decomposition achieving **40/40 (100.0%)** exact requirement count accuracy on the development split (`p50 = 0.96 ms`).
2. **Scope-Aware Evidence Bundles & Coverage-Aware Packing (`src/rag_chatbot/evidence_bundles.py`):**
   - Preserves sibling legal qualifiers (`hariç`, `ancak`, `yalnızca`, `halinde`) and bounded 1-hop cross-references (`2 nci maddeye göre`) with explicit `unresolved_references` tracking.
   - Separates unit answer-slot extraction from sibling qualifier metadata to prevent authority/amount leakage.
   - Requirement-aware retrieval and round-robin coverage-aware packing assign neutral, non-anchored presentation IDs (`S1..Sk`), raising complete context delivery from **20/40 (50.0%)** to **38/40 (95.0%)** (`40/40` pool recall).
3. **Persistent Seccomp-Isolated Local GGUF Runtime (`src/rag_chatbot/grounded/gguf_runtime.py`):**
   - Verifies both the pinned `llama.cpp b13019` tarball SHA-256 and every extracted shared library and relative symlink (`PINNED_RUNTIME_FILES` + `PINNED_RUNTIME_SYMLINKS`) before loading.
   - Enforces atomic clean staging (`safe_stage_extract_tar`) rejecting path traversal, duplicate/conflicting entries, hardlinks, devices, FIFOs, and escaping symlinks.
   - Loads `libllama.so.1.1.1` and the verified CPU backend (`libggml-cpu-haswell.so`, never `libggml-rpc.so`) via `ctypes` directly inside the spawn-isolated `ModelWorker` with kernel `libseccomp` network denial (`SOCKET_DENIED:1` / `EPERM`), OS pipe IPC (zero sockets, zero HTTP servers), and full KV-cache reset (`llama_memory_clear`) before every request.
4. **Independent Positive-Support Factual Verifier & Polarity (`src/rag_chatbot/factual_verification.py`):**
   - Enforces half-open `[effective_from, effective_to)` temporal validity, cross-document active conflict screening, typed constraints (numbers, `iş günü` vs `takvim günü`, duration units, numeric/rate amounts, authorities, channels/accounts, modality), positive concept grounding, non-active version reference guards, and Turkish prompt-injection blocking.
   - Enforces interrogated yes/no predicate grounding before accepting model-proposed polarity.
   - On matched preserved M4 (`Qwen3-4B`) proposals (`E5`), valid gold proposal acceptance rose from **4/34 (11.8%)** to **33/34 (97.1%)** while keeping incorrect proposal rejection at **18/18 (100.0%, 0 false accepts)**.
5. **Opt-In Candidate B Orchestrator & Shared Service/CLI/UI Integration (`src/rag_chatbot/grounded/candidate_b.py`, `settings.py`, `service.py`, `ui/server.py`, `ui/rendering.py`):**
   - `configs/generation-part-07.yaml` (`grounded-v1` + `Qwen/Qwen3-0.6B`) remains the unchanged repository default.
   - `configs/generation-part-10-1b-candidate-b.yaml` exposes opt-in `candidate-b-v1` across `AnswerService`, `rag-chatbot answer`, and `rag-chatbot serve`, with UI citation cards rendering neutral `[S1..Sk]` markers cleanly.

---

## 3. Experimental Findings (E1–E6)

- **E1 (`e1-question-analysis.json`):** `40/40` exact requirement counts (`p50 = 0.96 ms`), `10` genuine yes/no questions separated cleanly from polite request frames.
- **E2 (`e2-evidence-delivery.json`):** Pool complete recall `40/40 (100.0%)`; packed `pack8` and `pack10` complete delivery `38/40 (95.0%)` vs `20/40 (50.0%)` historical baseline.
- **E3 (`e3-runtime-benchmark.json`, `runtime-artifact-verification.json`, `worker-lifecycle-verification.json`):** Persistent worker eliminated per-call model reload (`1.84x–1.99x` warm speedup over PART 10.1a subprocess execution), verified `SOCKET_DENIED:1` kernel seccomp enforcement, hard timeout termination, and clean shutdown.
- **E4 (`e4-model-role-screening.json`, `e4-order-id-sensitivity.json`):** Predeclared 15-question screening across `joint_concise`, `per_requirement`, and `hybrid_disambiguate` showed `3/3` negative safety across all 6 model/strategy pairs; on `Qwen3-4B-Q4_K_M`, `joint_concise` (`9/12`) outperformed standalone `per_requirement` (`4/12`), while on `Qwen3-1.7B-Q8_0`, `per_requirement` (`7/12`) outperformed `joint_concise` (`5/12`). Neutral-ID (`S1..S3`) order sensitivity on standalone `Qwen3-4B` remained `3/6` invariant (`4/6` original vs `6/6` reversed), confirming why deterministic ranking and independent verification remain essential.
- **E5 (`e5-verifier-comparison.json`):** Independent positive-support verifier + active conflict screening accepted `33/34 (97.1%)` true gold M4 proposals (vs `4/34 = 11.8%` historically) with `0/18 (0.0%)` false accepts (also documenting that 8 Excel `xlsx` M4 proposals were exact `gold_slots` matches mislabeled by the legacy exact-span equality check).
- **E6 (`e6-full-dev-eval.json`):** On all 60 development questions, `Qwen3-1.7B-GGUF:Q8_0` (`hybrid_disambiguate`) outperformed `Qwen3-4B-GGUF:Q4_K_M` (`hybrid_disambiguate`) on accuracy (`36/40` vs `34/40`), citation support (`97.30%` vs `91.89%`), `p95` latency (`14.61 s` vs `29.53 s`), and peak RSS (`2101.8 MiB` vs `4489.1 MiB`), and was therefore selected in `configs/generation-part-10-1b-candidate-b.yaml`.

---

## 4. Known Limitations & Unmet Objectives

1. **Interactive 2-vCPU `p95` Latency (`B10B-23` `NOT_MET`):** While median latency dropped to `0.62 s`, `p95` latency is `14.61 s` (`Qwen3-1.7B-Q8_0`) and `29.53 s` (`Qwen3-4B-Q4_K_M`) whenever the persistent LLM worker runs prompt prefill on 2 AVX2 vCPUs (`~14–25 tok/s`), exceeding the `8.0 s` interactive `p95` target.
2. **Paraphrase Generalization:** Development paraphrase accuracy is `6/10 (60.0%)` (`3` false abstentions on lexical paraphrases `d-018`, `d-030`, `d-038`; `1` wrong-span acceptance on `d-006`). Because the PART 10 development split has been observed across multiple phases, unseen generalization must be measured in **PART 10.1c** on a fresh 100-question locked benchmark.
3. **Standalone Order Sensitivity (`B10B-16` `CONDITIONAL`):** Standalone `Qwen3-4B` exhibited `3/6` invariance under reversed slot order even with neutral `S1..S3` IDs.
4. **Release Gate Remains `BLOCKED`:** `P09-21`, `P09-27`, independent human annotation review, real document rights, and production Gradio CSP hardening remain unresolved.
