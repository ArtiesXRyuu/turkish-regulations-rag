# PART 10.1b — Decoupled Candidate B Evidence Architecture, Independent Factual Verification & Persistent Local GGUF Runtime

## 1. Executive Summary

PART 10.1b implements the revised decoupled **Candidate B** grounded QA architecture (`candidate-b-v1`) as an opt-in, versioned extension alongside the unchanged `grounded-v1` (`Qwen/Qwen3-0.6B`) default baseline.

Following final hardening (PR #11 reconciliation), all completed raw `E4`/`E6` JSONL records are preserved verbatim with SHA-256 hashes under `evidence/architecture-remediation-part-10-1b/experiment-records/`, original proxy metrics are retained verbatim alongside corrected separated metrics, technical failures are excluded from deliberate abstentions, and one justified hardened 60-question development rerun was executed on clean frozen commit `8b74cf45ae` (`Qwen/Qwen3-1.7B-GGUF:Q8_0`, `hybrid_disambiguate`).

| Metric | Historical Baseline (`grounded-v1` / `Qwen3-0.6B`) | Preserved `ee42e38` (`Qwen3-4B-Q4_K_M`, `hybrid`) | Preserved `ee42e38` (`Qwen3-1.7B-Q8_0`, `hybrid`) | Hardened `8b74cf4` (`Qwen3-1.7B-Q8_0`, `hybrid`) |
|---|---:|---:|---:|---:|
| Pool / Packed (`pack10`) / Model-Visible (`joint[:4]` / `per_req[:3]`) | — / 20/40 (50.0%) / — | 40/40 / 38/40 / 38/40 & 37/40 | 40/40 / 38/40 / 38/40 & 37/40 | 40/40 / 38/40 / 38/40 & 37/40 |
| Complete required evidence coverage (original proxy) | 4 / 40 (10.0%) | 34 / 40 (85.0%) | 36 / 40 (90.0%) | **36 / 40 (90.0%, CI `[77.0%, 96.0%]`)** |
| Strict automated complete answer correctness *(provisional; human adjudication `BLOCKED_NOT_PERFORMED`)* | — | 28 / 40 (70.0%) | 29 / 40 (72.5%) | **36 / 40 (90.0%, CI `[77.0%, 96.0%]`)** |
| — `direct` / `multi_evidence` / `scope` / `paraphrase` (strict) | 3 / 0 / 0 / 1 | — | 8 / 8 / 7 / 6 | **10 / 10 / 9 / 7** |
| Extra untraceable or unrelated Excel statements | — | 7 | 7 *(5 unrelated, 2 adjacent untraceable)* | **0** |
| Original proxy answer-level support / unsup | 4/4 (100% / 0%) | 34/37 (91.89% / 8.11%) | 36/37 (97.30% / 2.70%) | **36/36 (100.0% / 0.0%)** |
| Individual citation factual support | — | 44/47 (93.62%) | 46/47 (97.87%) | **46/46 (100.0%)** |
| Individual factual-claim support / unsup rate | — | 44/54 (81.48% / 18.52%) | 46/54 (85.19% / 14.81%) | **46/46 (100.0% / 0.0%)** |
| Rendered answer grounding verified | — | — | — | **36/36 (100.0%)** |
| Deliberate negative safety *(excl. technical failures)* | 20 / 20 (100.0%) | 20 / 20 (100.0%) | 20 / 20 (100.0%) | **20 / 20 (100.0%, CI `[83.9%, 100%]`)** |
| Technical failures (`TIMEOUT`/`INTERNAL_ERROR`/`INVALID_MODEL_OUTPUT`/`CONTEXT_BUDGET`) | 0 | 0 | 0 | **0** |
| Corrected abstention precision / F1 | 35.7% / 52.6% | 86.96% / 93.02% | 86.96% / 93.02% | **83.33% / 90.91%** |
| Grounded yes/no polarity (overall / answered) | — | 7/7 (100%) / 7/7 | 7/7 (100%) / 7/7 | **6/7 (85.7%) / 6/6 (100%, 0 inversions)** |
| Latency `p50` / `p95` (2-vCPU CPU-only, target `<= 8.0 s`) | ~24.7 s / — | 0.63 s / 29.53 s | 0.62 s / 14.61 s | **12.56 s / 15.72 s (`B10B-24 NOT_MET`)** |
| LLM-invoked questions / real GGUF prompt tokens (`p50`/`max`) | 60 / — | 25 (27 calls) / — | 25 (25 calls) / — | **31 (31 calls) / 313 / 410** |
| Peak worker RSS / Swap used | — | 4489.1 MiB / 0.01 MiB | 2101.8 MiB / 0.01 MiB | **2094.0 MiB / 0.01 MiB** |

**PART 10.1c Readiness Verdict:** `CONDITIONAL`.
**PART 09 Release Gate:** Remains `BLOCKED`.
**Provisional Model Governance:** `Qwen/Qwen3-1.7B-GGUF:Q8_0` is accepted only as a provisional development candidate for Candidate B based on operational advantages (lower latency and RSS than `Qwen3-4B-GGUF:Q4_K_M`), not as a qualified production model.

---

## 2. Implemented & Hardened Architecture Modules

1. **Unified Turkish Question Analysis (`src/rag_chatbot/question_analysis.py`):**
   - Canonical Turkish case folding (`I/İ/ı/i`), two-pass morphological stemming with consonant alternation, and closed administrative equivalences.
   - Polite request frames (`belirtir misiniz?`, `öğrenebilir miyim?`, `açıklar mısınız?`, `söyler misiniz?`) excluded from yes/no polarity; explicit duration interrogatives (`kaç iş günü`) prioritized over subject nouns (`bedel`/`ücret`).
   - Conservative multi-requirement decomposition: **40/40 (100.0%)** exact requirement count accuracy on the development split (`p50 = 0.96 ms`).
2. **Scope-Aware Evidence Bundles & Coverage-Aware Packing (`src/rag_chatbot/evidence_bundles.py`):**
   - Tabular/Excel rows (`article=None`) attach a sibling qualifier ONLY for an immediately following row (`row + 1`) with an explicit back-reference (`belirtilen istisna`, `bu hüküm`), eliminating all 5 unrelated Excel row pollutions observed in `ee42e38` while preserving genuine adjacent qualifiers (`d-016`, `d-032`) with explicit `{source_span, text}` metadata.
   - Bounded 1-hop cross-reference resolution with explicit `EvidenceBundle.unresolved_references` tracking.
   - Neutral `S1..Sk` presentation IDs, real `llama.cpp` GGUF vocabulary token counting, fail-closed `CONTEXT_BUDGET`, and strict prompt-visible ID validation (`OUT_OF_PROMPT_ID` -> `INVALID_MODEL_OUTPUT`).
3. **Persistent Seccomp-Isolated Local GGUF Runtime (`src/rag_chatbot/grounded/gguf_runtime.py`, `model_worker.py`, `grounded/service.py`):**
   - Verifies both pinned `llama.cpp b13019` tarball SHA-256 and all 17 runtime files + 6 relative symlinks before loading; rejects path traversal, duplicates, and escaping symlinks atomically (`safe_stage_extract_tar`).
   - Loads `libllama.so.1.1.1` + verified CPU backend inside spawn `ModelWorker` over OS pipes (zero sockets, zero HTTP, `libggml-rpc.so` never loaded) with `llama_memory_clear` before every call.
   - `AnswerService.start()` unconditionally enforces `network_denied=True` (`libseccomp`, `SOCKET_DENIED:1`) for `candidate-b-v1` `LOCAL_PRETRAINED` and fails closed (`WORKER_ISOLATION_UNAVAILABLE`) if unavailable.
   - Total request deadline enforced cooperatively and at the `ModelWorker.score(..., timeout=remaining)` OS process boundary across multi-requirement and polarity calls.
4. **Independent Positive-Support Factual Verifier, Scoped Polarity & Conflict Screening (`src/rag_chatbot/factual_verification.py`):**
   - Enforces half-open `[effective_from, effective_to)` temporal validity, unresolved essential cross-reference fail-closed (`UNRESOLVED_ESSENTIAL_CROSS_REFERENCE`), domain topic-discriminator grounding (removing topic nouns such as `burs`, `staj`, `arşiv` from `_GENERIC_DOMAIN_TERMS`), actor/scope oppositions (`lisans` vs `lisansüstü`), distinct action/relation grounding, explicit condition grounding, and rendered answer span traceability (`verify_rendered_answer_grounding`).
   - Clause-, predicate-, and light-verb-scoped `resolve_grounded_polarity()` prevents unrelated-clause negation (`"Öğrenci başvuru yapabilir. Başvuru ücreti iade edilmez."` -> `AFFIRMATIVE` for `"Öğrenci başvuru yapabilir mi?"`) and guards negative questions, compound predicates, and conditional prohibitions.
   - Cross-document AND same-document `detect_active_conflicts()` checks pairwise same-rule authority, modality, duration, amount, and polarity contradictions while excluding general-vs-scoped-exception pairs.
   - Verified against all 6 counterfactual factual-safety classes (`tests/unit/test_part_10_1b_candidate_b.py`).
5. **End-to-End Real GGUF Integration (`evidence/architecture-remediation-part-10-1b/actual-gguf-service-cli-ui-verification.json`):**
   - `configs/generation-part-07.yaml` (`grounded-v1` + `Qwen/Qwen3-0.6B`) remains the unchanged repository default.
   - Opt-in `configs/generation-part-10-1b-candidate-b.yaml` is verified end-to-end with **real `Qwen/Qwen3-1.7B-GGUF:Q8_0`** (`LOCAL_PRETRAINED`, `worker_network_denied=True`) across shared `AnswerService`, CLI `rag-chatbot answer`, and loopback Gradio UI `rag-chatbot serve` (`/healthz 200`, live queue answerable + negative abstention, `Host 403`, clean shutdown, closed socket).

---

## 3. Critical Scientific Findings & Deterministic-vs-LLM Contribution

1. **Real-BERT Deterministic Extractive Reference vs LLM Contribution (`deterministic-vs-llm-contribution.json`):**
   - `TEST_DOUBLE` in E6 was **not** model-free: it ran the real pinned Turkish BERT embedder (`dbmdz/bert-base-turkish-cased`), real native FAISS, the same candidate pool, and the same verifier, with 0 generation LLM calls.
   - On preserved `ee42e38` E6, `Qwen3-1.7B-Q8_0` (`hybrid_disambiguate`) yielded **0 improved, 0 harmed, 60/60 identical outcomes** vs the real-BERT deterministic reference while adding `+12.29 s` median / `+15.44 s` p95 latency on the 25 LLM-invoked questions. `Qwen3-4B-Q4_K_M` yielded **0 improved, 2 harmed** (`d-004`, `d-032`).
   - Because the PART 10 development split was previously observed and paraphrase generalization on unseen regulations is untested, the generation LLM is retained and `TEST_DOUBLE` is NOT promoted to a production mode.
2. **Evidence Integrity & Protocol Provenance (`protocol-provenance.json`, `evidence-manifest-sha256.json`):**
   - All 9 completed original E4/E6 JSONL files are committed under `evidence/architecture-remediation-part-10-1b/experiment-records/` (avoiding `raw/`, which `scripts/check_repository_security.py` rightly prohibits).
   - Disclosed provenance gaps: (a) initial pre-optimization E4 timeout attempt was deleted and is unrecoverable; (b) `e4-qwen3-4b-hybrid_disambiguate.jsonl` and `e4-qwen3-4b-joint_concise.jsonl` span the `d-042` polarity-fix boundary; (c) original `TEST_DOUBLE` per-question JSONL was not saved in `35982ee` (replayed explicitly as `e6-test-double-reference-replay.jsonl`).

---

## 4. Known Limitations & Unmet Objectives

1. **Interactive 2-vCPU Latency (`B10B-24` `FAIL`):** Hardened `Qwen3-1.7B-Q8_0` invokes the LLM on `31/60` questions, resulting in `p50 = 12.56 s` and `p95 = 15.72 s` (`> 8.0 s` target) on 2 AVX2 vCPUs (`deterministic-only p50 = 358.97 ms`, `LLM-only p50 = 13.73 s`).
2. **Independent Human Semantic Adjudication (`B10B-21` & `B10B-23` `BLOCKED`):** Automated strict correctness (`36/40 = 90.0%`, `multi_evidence = 10/10`) and individual citation/claim support (`46/46 = 100.0%`, `0.0%` unsupported) remain provisional pending independent human semantic review (`BLOCKED_NOT_PERFORMED`).
3. **Observed Development Split & Polarity Sensitivity (`B10B-14`):** Hardened overall yes/no polarity is `6/7 (85.71%)` due to conservative abstention on `d-012` (`6/6 = 100%` among answered yes/no, `0` inversions). Unseen generalization and paraphrase recall (`7/10 = 70.0%`) must be measured in **PART 10.1c** on a fresh 100-question locked benchmark.
4. **Standalone Order Sensitivity (`B10B-12`):** Standalone `Qwen3-4B` exhibited `3/6` invariance under reversed slot order even with neutral `S1..S3` IDs.
5. **Release Gate Remains `BLOCKED`:** `P09-21`, `P09-27`, human review, real document rights, and production Gradio CSP hardening remain unresolved.
