# Research Prototype Release Notes — `0.9.0.dev0`

> **Document Type:** Documentation-only closure notes (NOT a GitHub Release, NOT a Git version tag, NOT a `v1.0.0` stable release).
> **Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`
> **Repository Visibility at prototype delivery:** `PRIVATE`
> **Current hosting:** `PUBLIC`; unresolved release and redistribution gates remain open.
> **Production / Public Release Gate:** `BLOCKED`

---

## 1. Overview

`turkish-regulations-rag` `0.9.0.dev0` completes the 12-stage planned engineering lifecycle (PART 01 through PART 12) as a reproducible, CPU-first, **explicitly limited private research prototype** for source-grounded Turkish regulatory retrieval and question answering over approved synthetic corpora.

---

## 2. Highlights of Delivered Capabilities

- **Modular Python 3.12 Package (`src/rag_chatbot/`, 60 modules):** Refactored from legacy academic notebook snapshots (`legacy/sanitized/`, read-only) into a zero-runtime-dependency core package with staged hash-locked optional profiles (`documents`, `vector`, `ui`, `security`, `models-cpu`).
- **Hybrid Turkish Regulatory Retrieval:** Pinned `dbmdz/bert-base-turkish-cased` dense embeddings + native CPU `FAISS` + `BM25` + weighted RRF (`0.60`/`0.40`) over Turkish regulatory hierarchy (`BÖLÜM` / `MADDE` / `GEÇİCİ MADDE` / fıkra / bent), achieving `98.33%`–`100.0%` Macro/Complete Recall@10 across two locked unseen 100-question synthetic benchmarks.
- **Decoupled Candidate B Evidence Architecture:** Format-independent logical evidence units across `TXT`, `PDF` (soft-wrap reassembly), `DOCX`, and `XLSX` (logical row isolation), 1-hop cross-reference resolution, independent positive-support relational verification, 8-dimension typed active-conflict detection, exception-aware polarity, and deterministic `[S1]`/`[S2]` citation rendering.
- **Preferred Zero-LLM Demonstration Profile (`DETERMINISTIC_EXTRACTIVE`):** Explicit opt-in CLI & loopback Gradio UI profile (`configs/generation-part-10-1d-deterministic-research.yaml`) running pinned Turkish BERT + native `FAISS` with **zero generation-model calls** (`< 0.65 s` warm CPU query latency in local demonstration).
- **Optional Experimental Hybrid Profile (`HYBRID_LLM`):** Preserved opt-in `Qwen/Qwen3-1.7B-GGUF:Q8_0` over pinned `llama.cpp b13019` inside a Linux `PR_SET_NO_NEW_PRIVS` + `libseccomp` network-denied worker.
- **Security & Operational Hardening:** Path B safety patch (`4eb09bca`) resolving `F-01` prompt-injection publication and unverified polarity override in both execution profiles; SHA-256 artifact/model pinning; loopback-only Gradio UI (`127.0.0.1`, `share=False`, uploads/file-routes/telemetry disabled); `0` high-severity `Bandit` findings; clean git-history secret & protected-evidence scanning; Ubuntu + Windows Python 3.12 CI.
- **Complete Technical Documentation, Local Demonstration & Portfolio Package:** Comprehensive `README.md`, 5 architecture Mermaid diagrams, installation & physical workstation handoff guides, full research/evaluation history, security/trust boundaries, testing/reproducibility guide, TR/EN portfolio & 22 interview Q&As, 6 actual rendered UI screenshots, and a master technical booklet source index.

---

## 3. Explicit Non-Goals & Remaining Blockers

This `0.9.0.dev0` private research prototype is **not** production-ready and **not** authorized for public release:
- Turkish zero-lexical-overlap paraphrase verification (`A2`: `1/15` pre-patch) remains an open research limitation.
- Blinded 100-question human review remains `BLOCKED_NOT_PERFORMED`.
- Final safety patch (`4eb09bca`) was verified by targeted regression (`214` tests + `150` subtests + `2` seccomp) rather than a new full 100-question benchmark rerun.
- `P09-21` (OS-level worker filesystem confinement), `P09-27` (manual verification of historical Hugging Face credential revocation), real-document copyright/KVKK clearance, physical 32 GB workstation execution, and non-loopback deployment/CSP hardening remain open blockers (`docs/final-release-checklist.md`).

---

## 4. License Scope

Owner-approved [MIT License](../LICENSE), strictly scoped by [LICENSE-SCOPE.md](../LICENSE-SCOPE.md) to newly authored application code, synthetic fixtures, and original documentation. Historical archives (`legacy/sanitized/`), real institutional regulations, pretrained models, and third-party dependencies remain excluded under their respective terms.
