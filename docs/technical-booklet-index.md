# Technical Booklet Master Index

> **Purpose:** Historical repository-relative inventory for preparing a standalone technical booklet, engineering monograph, or portfolio deep-dive covering the entire lifecycle of `turkish-regulations-rag` (`0.9.0.dev0`).
> **Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE` (historical delivery visibility: `PRIVATE`; current GitHub hosting: `PUBLIC`; PART 09 release gate: `BLOCKED`).

---

## 1. Chronological Project Stages & Pull Request Registry

| Stage | Scope | PR | Merge / Key Commit | Primary Documentation | Evidence Directory |
|---|---|---|---|---|---|
| Legacy / Stage 01 | Academic notebook snapshot & security clearance | — | — | `docs/original-architecture.md`, `docs/original-technical-parameters.md`, `docs/security-clearance.md`, `docs/handoff/stage-02-summary.md` | `legacy/sanitized/` (read-only) |
| PART 01–06 | Modular recovery, baseline RAG, ingestion, chunking/FAISS, hybrid retrieval, Cloud handoff | PR #1 | `f9f0abaa06f3b5bde34cf4cdd7c79b14f5b5f64f` | `docs/recovery-map.md`, `docs/baseline-pipeline.md`, `docs/document-ingestion.md`, `docs/chunking-strategies.md`, `docs/vector-index-architecture.md`, `docs/retrieval-architecture.md`, `docs/cloud-handoff.md` (historical revision `57785222a3de28f728770e95bcf543186a8d1714`) | `evidence/migration/`, `evidence/baseline/`, `evidence/ingestion/`, `evidence/indexing/`, `evidence/retrieval/` |
| PART 06.5 | Linux runtime remediation, native FAISS, span-v1 | PR #2 | `79ab6e7a92739d9119f4d6ddea0710811b90180b` | `docs/runtime-remediation.md`, `docs/cloud-environment-setup.md` | `evidence/remediation/` |
| PART 06.6 | Pretrained validation prep & span-v2 refinement | PR #3 | `9885b898df5f84ce7cee8abfcc9c3918c56ab9f1` | `docs/retrieval-ablation.md`, `docs/evidence-assessment.md` | `evidence/remediation-06-6/` |
| PART 06.7–06.8 | Pinned CPU model acquisition, BERT/Qwen/BGE CPU validation & structured source evidence | PR #4 | `526023944ec76ce9cbd2ff3075494676f9f1ae0a` | `docs/model-acquisition.md`, `docs/embedding-model-evaluation.md`, `docs/reranker-evaluation.md`, `docs/semantic-evidence-architecture.md` | `evidence/remediation-06-7/`, `evidence/remediation-06-8/` |
| PART 07 | Local grounded generation (`grounded-v1`, `Qwen/Qwen3-0.6B`) & claim verification | PR #5 | `733e8e4a80362b822f53099898f5a7ea628b918a` | `docs/generation-architecture.md`, `docs/grounded-generation.md`, `docs/claim-verification.md`, `docs/citation-validation.md`, `docs/local-model-selection.md` | `evidence/generation/` |
| PART 08 | Loopback Turkish Gradio UI & operational security | PR #6 | `2f7e83a9763d37a2025d2fe232d8e870c62a307b` | `docs/gradio-architecture.md`, `docs/local-ui-quickstart.md`, `docs/operational-security.md` | `evidence/ui/` |
| PART 09 | Automated testing, security hardening, `libseccomp` isolation & Ubuntu/Windows CI | PR #7 | `063cdf0d05e6f5618320594116e7c0a97d51ad30` | `docs/testing-strategy.md`, `docs/reproducible-installation.md`, `docs/runtime-isolation.md`, `docs/security-assessment.md`, `docs/security-release-gate.md`, `docs/continuous-integration.md`, `docs/software-supply-chain.md` | `evidence/testing-security/` |
| PART 10 | 120-question synthetic Turkish regulatory benchmark & CPU performance | PR #8, PR #9 | `b7c5cba600998fbd32bb89715dc9795b8654400b`, `27613d47d062adf76009ef42043309d21977e3ff` | `docs/benchmark-part-10.md`, `docs/engineering-handoff-part-10.md` (historical revision `57785222a3de28f728770e95bcf543186a8d1714`), `docs/engineering-handoff-index.json` (historical snapshot index) | `evidence/benchmark/` |
| PHASE 04 & PART 10.1a | Oracle-Context diagnostics & controlled model selection (`Qwen3-0.6B`, `1.7B-Q8_0`, `4B-Q4_K_M`) | PR #10 | `8d5f2eef6546a255ff3e1ff5c848b700518261f6` | `docs/oracle-diagnostic-reproduction.md`, `docs/model-selection-part-10-1a.md`, `docs/candidate-b-implementation-design.md` | `evidence/oracle-diagnostics/`, `evidence/model-selection-part-10-1a/` |
| PART 10.1b | Opt-in decoupled Candidate B (`candidate-b-v1`), positive-support verifier & persistent seccomp GGUF runtime | PR #11 | `5ba12f4661b20ea4e7d8d263e85080e6db713817` | `docs/candidate-b-part-10-1b.md` | `evidence/architecture-remediation-part-10-1b/` |
| PART 10.1c | Frozen unseen 20-doc / 100-question generalization benchmark (Deterministic vs Hybrid `Qwen3-1.7B-Q8_0`) | PR #12 | `0d4c8bc6a1c1907b102cd33426b45ab18501aa52` | `docs/fresh-benchmark-part-10-1c.md` | `evidence/fresh-benchmark-part-10-1c/`, `data/evaluation/part-10-1c/` |
| PART 10.1d + Path B | Targeted generalization remediation, domain-disjoint 100q validation, independent audit & final safety patch (`4eb09bca`) | PR #13 | `cc6c0f4c535fdce5804f657c1b901f475c74a95e` | `docs/targeted-remediation-part-10-1d.md`, `docs/audit-summary-part-10-1d-pr13.md`, `docs/final-safety-patch-part-10-1d.md` | `evidence/targeted-remediation-part-10-1d/`, `evidence/final-safety-patch-part-10-1d/`, `data/evaluation/part-10-1d/` |
| PART 11 | Final technical documentation, reproducible local demonstration, screenshots & portfolio preparation | PR #14 | `9314472a1cee7f14effb9910bb6150afb16560a3` | `README.md`, `docs/architecture.md`, `docs/installation.md`, `docs/research-evaluation-history.md`, `docs/security-and-trust-boundaries.md`, `docs/testing-and-reproducibility.md`, `docs/portfolio-and-interview.md`, `docs/technical-booklet-index.md` | `evidence/part-11-demo/` |
| PART 12 | Final private research prototype delivery, repository integrity, blocker register & project closure | Branch `part-12-final-delivery` | Current PR | `docs/final-delivery.md`, `docs/final-release-checklist.md`, `docs/final-workstation-handoff.md`, `docs/research-prototype-release-notes.md` | `evidence/part-12-final-delivery/` |

---

## 2. Core Technical Architecture & Design Decisions

| Topic | Primary Reference | Key Summary |
|---|---|---|
| Overall Component & Pipeline Architecture | `docs/architecture.md` | Five Mermaid diagrams: component layout, ingestion/indexing, question-to-answer Candidate B flow, deterministic vs hybrid execution, security/trust boundaries |
| Original Academic Baseline vs Modern System | `docs/original-architecture.md`, `docs/original-technical-parameters.md`, `docs/recovery-map.md` | Traceability from legacy `deneme3.ipynb` to modular Python 3.12 package |
| Ingestion, Structure & Versioning | `docs/document-ingestion.md`, `docs/document-versioning.md`, `docs/corpus-policy.md`, `docs/data-governance.md` | TXT/PDF/DOCX/XLSX parsing, Turkish legal hierarchy (`BÖLÜM`/`MADDE`/`GEÇİCİ MADDE`/fıkra/bent), fail-closed temporal eligibility |
| Chunking & Vector Index Lifecycle | `docs/chunking-strategies.md`, `docs/vector-index-architecture.md`, `docs/index-lifecycle.md`, `docs/model-and-index-lifecycle.md` | Deterministic spans, native FAISS CPU, descriptor compatibility checks |
| Hybrid Retrieval & Query Processing | `docs/retrieval-architecture.md`, `docs/query-processing.md`, `docs/retrieval-ablation.md`, `docs/reranker-evaluation.md` | Turkish normalization, BM25 + dense BERT + weighted RRF (`0.60`/`0.40`), disabled BGE reranker under CPU latency policy |
| Decoupled Candidate B & Verification | `docs/candidate-b-implementation-design.md`, `docs/candidate-b-part-10-1b.md`, `docs/claim-verification.md`, `docs/citation-validation.md` | Separation of question analysis, scope-aware format-independent bundles, selection, independent positive-support & typed-conflict verification, deterministic rendering |
| Local Gradio UI & Loopback Controls | `docs/gradio-architecture.md`, `docs/local-ui-quickstart.md`, `docs/operational-security.md` | Loopback `127.0.0.1` binding, `share=False`, upload/file-route blocking, synthetic warning banner, validated source cards |

---

## 3. Pinned Pretrained Models, Runtime Binaries & Exact Hashes

All pretrained models and runtime binaries are stored outside Git (default `.rag-models/`) and verified by exact commit revision and SHA-256 hash prior to execution.

| Role | Model / Artifact | Revision / Tag | License | Primary Artifact File & SHA-256 | Inventory Source |
|---|---|---|---|---|---|
| Dense Embedding (Active Demo & Benchmark) | `dbmdz/bert-base-turkish-cased` | `b6e1de16c983e0f2c70664591ea3f22810072608` | MIT | `model.safetensors` (`444,996,256` B): `18e29c6c61a046ab18fa48aeec3dce1285b09c5648d9ba68da1474940b9a9fcd` | `src/rag_chatbot/model_inventory.py` |
| Evaluated Alternative Embedding | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | Apache-2.0 | `model.safetensors` (`1,191,586,416` B): `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd` | `src/rag_chatbot/model_inventory.py` |
| Evaluated Cross-Encoder Reranker (Disabled by Default) | `BAAI/bge-reranker-v2-m3` | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | Apache-2.0 | `model.safetensors` (`2,271,071,852` B): `d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286` | `src/rag_chatbot/model_inventory.py` |
| Evaluated Multilingual NLI (PART 06.8) | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` | MIT | `model.safetensors` (`557,652,046` B): `65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e` | `src/rag_chatbot/model_inventory.py` |
| Legacy Default Generation (`grounded-v1`) | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | `model.safetensors` (`1,503,300,328` B): `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` | `src/rag_chatbot/grounded/inventory.py` |
| Optional Hybrid GGUF Generation (Provisional) | `Qwen/Qwen3-1.7B-GGUF` (`Q8_0`) | `90862c4b9d2787eaed51d12237eafdfe7c5f6077` | Apache-2.0 | `Qwen3-1.7B-Q8_0.gguf` (`1,834,426,016` B): `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a` | `src/rag_chatbot/grounded/gguf_runtime.py` |
| Evaluated Alternative GGUF (PART 10.1a/10.1b) | `Qwen/Qwen3-4B-GGUF` (`Q4_K_M`) | `bc640142c66e1fdd12af0bd68f40445458f3869b` | Apache-2.0 | `Qwen3-4B-Q4_K_M.gguf` (`2,497,280,256` B): `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` | `src/rag_chatbot/grounded/gguf_runtime.py` |
| Local GGUF CPU Runtime Binary (Linux x64) | `ggml-org/llama.cpp` | `b13019` | MIT | `llama-b13019-bin-ubuntu-x64.tar.gz` (`23,809,332` B): `f9f088c9ec75e5a6efbd601edaabba8007d047ceba416d02200c9d02c5812c16` | `src/rag_chatbot/grounded/gguf_runtime.py` |

---

## 4. Source Module Inventory (`src/rag_chatbot/` — 60 Modules)

| Subsystem | Modules | Responsibility |
|---|---|---|
| CLI & Entry Points | `__init__.py`, `__main__.py`, `cli.py`, `ingestion_cli.py`, `indexing_cli.py`, `retrieval_cli.py`, `grounded/cli.py` | Top-level `rag-chatbot` CLI (`build-index`, `query`, `ingest`, `retrieve`, `answer`, `serve`, `validate-manifest`, etc.) |
| Configuration & Schemas | `config.py`, `schemas.py`, `grounded/settings.py`, `ui/settings.py` | Typed YAML profile loading, data contracts, temporal/eligibility schemas |
| Ingestion & Structure | `document_input.py`, `document_parsers.py`, `document_structure.py`, `ingestion.py`, `preprocessing.py`, `corpus.py`, `synthetic.py` | Safe file handling, TXT/PDF/DOCX/XLSX parsers, Turkish legal hierarchy, synthetic development fixtures |
| Chunking, Embeddings & Vector Store | `chunking.py`, `advanced_chunks.py`, `embeddings.py`, `embedding_providers.py`, `vectorstore.py`, `index_lifecycle.py`, `indexing_corpus.py`, `acquisition.py`, `model_inventory.py` | Article/span chunking, native FAISS CPU, Turkish BERT provider, pinned SHA-256 artifact checks |
| Hybrid Retrieval & Reranking | `pipeline.py`, `query_processing.py`, `ranking.py`, `reranking.py`, `retrieval.py`, `retrieval_engine.py`, `retrieval_evaluation.py`, `development_eval.py`, `evaluation/__init__.py`, `evaluation/metrics.py` | Turkish query normalization, BM25 + dense FAISS + weighted RRF, optional reranking, retrieval metrics |
| Evidence, Verification & Candidate B | `question_analysis.py`, `evidence_bundles.py`, `factual_verification.py`, `evidence_assessment.py`, `semantic_evidence.py`, `source_support.py`, `generation.py` | Turkish question decomposition, PDF/XLSX format-independent bundles, 1-hop cross-refs, positive relational & typed-conflict verification |
| Grounded Generation & Isolated Workers | `model_worker.py`, `worker_isolation.py`, `grounded/__init__.py`, `grounded/candidate_b.py`, `grounded/claims.py`, `grounded/gguf_runtime.py`, `grounded/inventory.py`, `grounded/local_model.py`, `grounded/pipeline.py`, `grounded/prompts.py`, `grounded/service.py` | Spawn-isolated worker processes, Linux `PR_SET_NO_NEW_PRIVS` + `libseccomp` network denial, `DETERMINISTIC_EXTRACTIVE` & `HYBRID_LLM` Candidate B execution, legacy `grounded-v1` |
| Loopback Gradio UI | `ui/__init__.py`, `ui/presentation.py`, `ui/rendering.py`, `ui/security.py`, `ui/server.py`, `ui/settings.py` | Loopback Turkish Gradio 6.33 UI, validated source cards, corpus status & health panel, upload/file-route blocking |

---

## 5. Configuration Profiles Inventory (`configs/`)

| Config File | Role | Notes |
|---|---|---|
| `configs/generation-part-10-1d-deterministic-research.yaml` | **Preferred local demo profile** (`DETERMINISTIC_EXTRACTIVE`, `candidate-b-deterministic-v1`) | Zero generation-model calls; pair with `configs/retrieval-part-06-8.yaml` + `--backend faiss --embedding-descriptor part-06.7-bert.json` |
| `configs/retrieval-part-06-8.yaml` | Active hybrid retrieval profile | Pinned Turkish BERT + FAISS + BM25 + weighted RRF; BGE reranker disabled |
| `configs/generation-part-10-1b-candidate-b.yaml` | Opt-in Hybrid Candidate B profile (`candidate-b-v1`, `Qwen3-1.7B-GGUF:Q8_0`) | Preserved unchanged; requires local GGUF + `llama.cpp b13019` |
| `configs/generation-part-07.yaml` | Legacy default `grounded-v1` (`Qwen/Qwen3-0.6B`) | Preserved unchanged for backward compatibility |
| `configs/ui-part-08.yaml` | Loopback Gradio UI settings | `127.0.0.1`, sharing/telemetry/uploads disabled |
| `configs/baseline.yaml`, `configs/ingestion.yaml`, `configs/chunking.yaml`, `configs/indexing.yaml`, `configs/retrieval.yaml`, `configs/reranking.yaml`, `configs/embedding-evaluation.yaml`, `configs/retrieval-remediation.yaml`, `configs/retrieval-part-06-6.yaml`, `configs/retrieval-part-06-7.yaml`, `configs/benchmark-part-10.yaml`, `configs/benchmark-part-10-development.yaml` | Historical stage & benchmark profiles | Preserved verbatim for reproducibility |

---

## 6. Benchmark Datasets, Results, Failed Approaches & Limitations

| Reference | Contents |
|---|---|
| `docs/research-evaluation-history.md` | Full chronological table of benchmark numbers, 5 strict interpretation rules (dev vs unseen, pre-patch vs post-patch), corrected PART 10.1d breakdown, and F-01..F-10 audit addendum |
| `data/evaluation/part-10/` & `evidence/benchmark/` | 120-question synthetic PART 10 benchmark (dev + locked splits) |
| `evidence/oracle-diagnostics/phase-04/` & `evidence/model-selection-part-10-1a/` | Oracle-Context diagnostic proof & `M0–M4` model comparison (`Qwen3-0.6B`, `1.7B-Q8_0`, `4B-Q4_K_M`) |
| `evidence/architecture-remediation-part-10-1b/` | `E1–E6` experiments & hardened dev rerun (`36/40 = 90.0%` dev strict — development split only) |
| `data/evaluation/part-10-1c/` & `evidence/fresh-benchmark-part-10-1c/` | First unseen 20-doc / 100-question benchmark (`100.0%` R@10; Profile A `38.33%` strict / `42.50%` safe vs Profile B `41.67%` strict / `67.50%` safe; 6 generalization defects identified) |
| `data/evaluation/part-10-1d/` & `evidence/targeted-remediation-part-10-1d/` | Domain-disjoint municipal 20-doc / 100-question unseen benchmark (pre-patch: `98.33%` Macro R@10, `0.0%` unsupported claims, `0` fabricated citations; Profile A `32/60` strict / `37/40` safe / `3.783 s` p95 vs Profile B `34/60` strict / `35/40` safe / `31.867 s` p95, net `+0` LLM gain; `A2` paraphrases `1/15`) |
| `evidence/final-safety-patch-part-10-1d/` | Path B post-audit safety patch verification (`F-01`–`F-10` closure, `366` automated tests, `0` high Bandit findings) |

### Key Failed / Rejected Approaches Documented

1. **Single-shot end-to-end small LLM (`Qwen3-0.6B`, `grounded-v1`):** Failed schema compliance, claim completeness, and safe abstention even with Oracle context.
2. **Default CPU cross-encoder reranking (`BAAI/bge-reranker-v2-m3`):** Excessive per-query CPU latency (`> 5 s` overhead) relative to marginal gain over `98.33%–100.0%` hybrid R@10.
3. **4B GGUF (`Qwen3-4B-GGUF:Q4_K_M`) on CPU:** Too slow for interactive local research budgets (`> 25 s` typical generation latency).
4. **Heuristic span-v1 / span-v2 / span-v3 rule tuning (PART 06.5–06.7):** Improved observed dev controls (`28/30`, `19/19`) but dropped sharply on fresh unseen controls (`8/19`, `9/26`), motivating frozen unseen benchmarking.
5. **Hybrid `Qwen3-1.7B-GGUF:Q8_0` as default demo mode:** After PART 10.1d deterministic remediation, hybrid LLM added ~8.4x p95 latency (`31.867 s` vs `3.783 s`) with `+0` statistically significant net gain (`p = 1.0`).

---

## 7. Security Decisions, Testing & Reproducible Commands

| Topic | Primary Reference |
|---|---|
| Security & Trust Boundaries (Local inference, prompt injection, artifact pinning, `libseccomp`, `P09-21`/`P09-27`/`D10D-28`) | `docs/security-and-trust-boundaries.md`, `docs/security-assessment.md`, `docs/security-release-gate.md`, `docs/runtime-isolation.md`, `docs/audit-summary-part-10-1d-pr13.md`, `docs/final-safety-patch-part-10-1d.md` |
| Installation, Model Pinning & Troubleshooting | `docs/installation.md`, `docs/cloud-environment-setup.md`, `docs/reproducible-installation.md`, `docs/development-environment.md`, `docs/troubleshooting.md` |
| Testing Strategy, CI & Reproducibility | `docs/testing-and-reproducibility.md`, `docs/testing-strategy.md`, `docs/continuous-integration.md`, `.github/workflows/ci.yml` |
| Automated Security & Integrity Scanner | `scripts/check_repository_security.py` |

---

## 8. PART 11 Reproducible Demonstration & Visual Evidence (`evidence/part-11-demo/`)

| Artifact | Purpose |
|---|---|
| `evidence/part-11-demo/demonstration-records.json` | 6 illustrative local Turkish regulatory demo cases (`demo-01`..`demo-06`) + strict undated fail-closed temporal control (`demo-07-temporal-undated-policy`) using real pinned Turkish BERT + native FAISS + `DETERMINISTIC_EXTRACTIVE` (`0` LLM calls) |
| `evidence/part-11-demo/cli-verification.json` | End-to-end CLI execution record (`--mode DETERMINISTIC_EXTRACTIVE --backend faiss --embedding-descriptor part-06.7-bert.json --allow-undated-fixtures --format json`) |
| `evidence/part-11-demo/ui-verification.json` | Loopback Gradio UI verification (`127.0.0.1`, `0` external network requests, `0` JS page errors) |
| `evidence/part-11-demo/screenshots/desktop-initial-health.png` | Desktop initial UI (`1440x900`) showing zero-LLM badge, synthetic warning, and BERT+FAISS health panel |
| `evidence/part-11-demo/screenshots/desktop-supported.png` | Desktop single-source verified Turkish answer + `[S1]` card |
| `evidence/part-11-demo/screenshots/desktop-multi-source.png` | Desktop multi-requirement Turkish answer + `[S1]` & `[S2]` cards across 2 synthetic documents |
| `evidence/part-11-demo/screenshots/desktop-abstention.png` | Desktop safe abstention (`INSUFFICIENT_EVIDENCE`) with 0 citation cards |
| `evidence/part-11-demo/screenshots/desktop-adversarial-refusal.png` | Desktop adversarial prompt-injection refusal (`AMBIGUOUS_QUESTION`) with 0 citation cards and 0 LLM calls |
| `evidence/part-11-demo/screenshots/mobile-condition-supported.png` | Mobile-width (`390x844`) responsive UI showing condition/excuse answer with governing article scope and source card |
| `evidence/part-11-demo/repository-verification.json` | Verified branch, PR #13 merge baseline, visibility, version, and working-tree checks |
| `evidence/part-11-demo/documentation-inventory.json` & `documentation-validation.json` | Automated link, repo-relative path, Mermaid syntax, and accuracy-claim checks |
| `evidence/part-11-demo/historical-evidence-integrity.json` | Immutability verification for historical evidence directories, datasets, and default configs |
| `evidence/part-11-demo/regression-summary.json` & `security-summary.json` | Fresh Pytest regression, Linux `libseccomp` isolation, `Bandit`, and repository security scanner outputs |
| `evidence/part-11-demo/acceptance-matrix-p11.json` | Complete `P11-01`..`P11-20` acceptance verification matrix |
| `evidence/part-11-demo/evidence-manifest-sha256.json` | Final SHA-256 digest manifest covering every file and screenshot in `evidence/part-11-demo/` |

---

## 9. PART 12 Final Delivery & Closure Evidence (`evidence/part-12-final-delivery/`)

| Artifact | Purpose |
|---|---|
| `docs/final-delivery.md` | Consolidated private research prototype delivery summary, accepted architecture, mandatory CLI flags, and final evidence index |
| `docs/final-release-checklist.md` | Original `REL01`–`REL03` contract, categorized unresolved blocker register (research vs product vs production/public), and manual user actions (`P09-27` credential revocation steps) |
| `docs/final-workstation-handoff.md` | Reproducible setup and execution guide for the user's separate physical ~32 GB Linux workstation |
| `docs/research-prototype-release-notes.md` | Documentation-only closure notes for `0.9.0.dev0` (not a GitHub Release or `v1.0.0` tag) |
| `evidence/part-12-final-delivery/final-project-handoff-index.json` | Machine-readable master handoff index linking stages, PRs, configs, models, evidence manifests, and booklet source locations |
| `evidence/part-12-final-delivery/part-11-acceptance-reconciliation.json` | Reconciliation of original `P11-01`–`P11-20` criteria plus merged PR #14 & CI run `47718343011` verification |
| `evidence/part-12-final-delivery/final-release-blocker-register.json` | Machine-readable 3-category unresolved blocker register |
| `evidence/part-12-final-delivery/final-acceptance-matrix.json` | Original `REL01`–`REL03` and `P12-01`–`P12-18` acceptance matrix |
| `evidence/part-12-final-delivery/historical-evidence-verification.json` | SHA-256 verification of all 5 frozen historical manifests (PART 10.1b 36, 10.1c 28, 10.1d 38, safety patch 19, PART 11 demo 16 files) |
| `evidence/part-12-final-delivery/evidence-manifest-sha256.json` | Final SHA-256 digest manifest covering every artifact under `evidence/part-12-final-delivery/` |

### Explicitly Unavailable Records (Do Not Fabricate in Future Technical Booklet)

1. **Historical Prompt Transcripts & Raw Interactive Chat Logs:** Full turn-by-turn historical prompt transcripts from earlier engineering sessions are not stored inside the repository.
2. **Blinded Human Evaluation Scores:** Prepared 100-question blinded review packages exist in `evidence/fresh-benchmark-part-10-1c/` and `evidence/targeted-remediation-part-10-1d/`, but independent human scoring remains `BLOCKED_NOT_PERFORMED`.
3. **Post-Patch Full 100-Question Benchmark:** The Path B safety patch (`4eb09bca`) was verified via targeted regression (`214` tests + `150` subtests + `2` seccomp) and actual-model smoke checks, not a new 100-question benchmark.
4. **Physical 32 GB Workstation Execution Logs:** Commands in `docs/final-workstation-handoff.md` were verified on remote Linux x86_64; physical-workstation runs have not yet been executed.
5. **External `P09-27` Credential Revocation Proof:** External Hugging Face account token status is outside repository visibility and requires manual user verification.
6. **External Final PDF Technical Booklet:** To be authored separately outside PART 12 using this index and `evidence/part-12-final-delivery/final-project-handoff-index.json`.
