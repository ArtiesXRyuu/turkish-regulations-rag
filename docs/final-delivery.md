# Final Private Research Prototype Delivery Summary

> **Project:** `turkish-regulations-rag`
> **Package Version:** `0.9.0.dev0` (no `v1.0.0` release tag)
> **Final Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`
> **Repository Visibility at PART 12 delivery:** `PRIVATE`
> **Current hosting:** `PUBLIC`; this change does not close the historical release, rights or credential gates.
> **Production / Public Release Gate:** `BLOCKED` (separate from private research-prototype delivery)

---

## 1. Purpose & Closure Scope

`turkish-regulations-rag` is a CPU-first local research prototype investigating source-grounded Turkish regulatory question answering, hybrid retrieval, format-independent evidence bundling (`TXT`/`PDF`/`DOCX`/`XLSX`), independent positive-support factual verification, and fail-closed operational security without model training, fine-tuning, cloud LLM APIs, or mandatory GPUs.

PART 12 concludes the planned engineering roadmap (PART 01 through PART 12) as an **explicitly limited private research prototype**. It is **not**:
- Production-ready legal advice,
- A certified regulatory decision system,
- A fully validated institutional information service,
- A universally secure chatbot, or
- An independently human-validated legal question-answering product.

---

## 2. Accepted Architecture & Mandatory CLI Configuration

The accepted application implements the decoupled **Candidate B** pipeline (`candidate-b-deterministic-v1` preferred; `candidate-b-v1` optional hybrid):

1. **Question Analysis & Adversarial Guard (`src/rag_chatbot/question_analysis.py`):** Turkish case-folding (`İ/ı/I/i`), typed multi-requirement decomposition, and early rejection of adversarial prompt-injection overrides (`AMBIGUOUS_QUESTION`, `0` citations, `0` LLM calls).
2. **Temporal Eligibility & Hybrid Retrieval (`src/rag_chatbot/retrieval_engine.py`):** Fail-closed temporal gating (`UNCERTAIN_EFFECTIVE_STATUS` for undated records unless explicitly opted in), followed by pinned `dbmdz/bert-base-turkish-cased` + native CPU `FAISS` + `BM25` + weighted RRF (`0.60` dense / `0.40` BM25). Cross-encoder reranking (`BAAI/bge-reranker-v2-m3`) remains disabled by default under the CPU latency policy.
3. **Format-Independent Evidence Bundling (`src/rag_chatbot/evidence_bundles.py`):** Governing Turkish regulatory scope attachment (`BÖLÜM` / `MADDE` / `GEÇİCİ MADDE` / fıkra / bent), PDF soft-wrap reassembly, XLSX logical row isolation, 1-hop cross-reference resolution, and neutral `S1..Sk` slot packaging.
4. **Selection (`src/rag_chatbot/grounded/candidate_b.py`):**
   - **Preferred Demonstration Profile:** `DETERMINISTIC_EXTRACTIVE` (`configs/generation-part-10-1d-deterministic-research.yaml`, `0` generation-model calls; active local Turkish BERT embedding inference).
   - **Optional Experimental Hybrid Profile:** `HYBRID_LLM` (`configs/generation-part-10-1b-candidate-b.yaml`, `Qwen/Qwen3-1.7B-GGUF:Q8_0` over pinned `llama.cpp b13019` inside a Linux `PR_SET_NO_NEW_PRIVS` + `libseccomp` network-denied worker).
   - **Legacy Default Preserved Unchanged:** `grounded-v1` (`configs/generation-part-07.yaml`, `Qwen/Qwen3-0.6B`).
5. **Independent Verification & Deterministic Rendering (`src/rag_chatbot/factual_verification.py`, `src/rag_chatbot/grounded/candidate_b.py`):** Positive relational support, generalized 8-dimension typed active-conflict detection, exception-aware polarity, future/undated dominance guard, and deterministic `[S1]`/`[S2]` citation rendering with exact character spans and disclaimers.
6. **Shared Service, CLI & Loopback Gradio UI (`src/rag_chatbot/grounded/service.py`, `src/rag_chatbot/cli.py`, `src/rag_chatbot/ui/`):** Loopback `127.0.0.1` binding, `share=False`, disabled uploads/file-routes/telemetry, and validated source cards.

### Mandatory CLI Flags for Real Retrieval

When invoking `python -m rag_chatbot answer` in `DETERMINISTIC_EXTRACTIVE` mode, always pass:

```bash
--config configs/retrieval-part-06-8.yaml \
--generation-config configs/generation-part-10-1d-deterministic-research.yaml \
--mode DETERMINISTIC_EXTRACTIVE \
--backend faiss \
--embedding-descriptor part-06.7-bert.json
```

**Why `--backend faiss --embedding-descriptor part-06.7-bert.json` are mandatory:** Without both flags, the CLI defaults to the model-free `HashProvider` test-double backend designed for offline unit/CI smoke tests rather than loading the verified pinned `dbmdz/bert-base-turkish-cased` + native `FAISS` retrieval stack.

See `docs/architecture.md` (5 Mermaid diagrams) and `docs/final-workstation-handoff.md` for full operational details.

---

## 3. Pinned Model Inventory, Codebase & Configuration Summary

- **Source Package (`src/rag_chatbot/`):** `60` Python modules, zero runtime third-party dependencies in the core stdlib package (`pyproject.toml`, Python 3.12).
- **Configurations (`configs/`):** `17` YAML profiles (preferred demo: `configs/generation-part-10-1d-deterministic-research.yaml` + `configs/retrieval-part-06-8.yaml`; legacy defaults preserved unchanged).
- **Pinned Pretrained Models & Runtime (Stored Outside Git in `.rag-models/`):**
  - `dbmdz/bert-base-turkish-cased` (`b6e1de16c983e0f2c70664591ea3f22810072608`, MIT) — Active demo & benchmark dense embedding.
  - `Qwen/Qwen3-1.7B-GGUF:Q8_0` (`90862c4b9d2787eaed51d12237eafdfe7c5f6077`, Apache-2.0) + `ggml-org/llama.cpp b13019` (MIT) — Optional experimental hybrid generation.
  - `Qwen/Qwen3-0.6B` (`c1899de289a04d12100db370d81485cdf75e47ca`, Apache-2.0) — Legacy `grounded-v1` default.
  - Historical evaluated models: `Qwen/Qwen3-Embedding-0.6B`, `BAAI/bge-reranker-v2-m3`, `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, `Qwen/Qwen3-4B-GGUF:Q4_K_M`.
  - Exact byte sizes and SHA-256 digests: `docs/installation.md`, `docs/technical-booklet-index.md`, `src/rag_chatbot/model_inventory.py`, `src/rag_chatbot/grounded/gguf_runtime.py`.

---

## 4. Repository & Pull Request History

All 14 prior pull requests (`PR #1` through `PR #14`) are merged on `main` (`9314472a1cee7f14effb9910bb6150afb16560a3`), progressing cleanly from PART 01–06 Cloud migration (`PR #1`) through PART 06.5–06.8 retrieval/model validation (`PR #2`–`#4`), PART 07–09 generation/UI/testing-security (`PR #5`–`#7`), PART 10 & 10.1a–10.1d benchmark/remediation/safety patch (`PR #8`–`#13`), and PART 11 documentation/demo (`PR #14`). Complete PR and commit registry: `docs/technical-booklet-index.md`.

---

## 5. Preserved Demonstration, Research Conclusions & Regression Evidence

- **PART 11 Local Demonstration (`evidence/part-11-demo/`):** 7 approved synthetic fixtures (`17` chunks), real pinned Turkish BERT + native `FAISS` + `DETERMINISTIC_EXTRACTIVE` (`0` LLM calls): 4 verified source-grounded answers, 1 safe abstention (`INSUFFICIENT_EVIDENCE`), 1 adversarial prompt-injection refusal (`AMBIGUOUS_QUESTION`), 1 strict undated temporal refusal (`UNCERTAIN_EFFECTIVE_STATUS`), verified CLI JSON output (`cli-verification.json`), and loopback Gradio UI verification (`ui-verification.json`, `0` external requests, `0` JS errors, 6 actual PNG screenshots in `evidence/part-11-demo/screenshots/`). These are illustrative demonstrations, not a statistical benchmark.
- **Historical Benchmark Conclusions (Strict Provenance Separation):**
  - *PART 10.1b (Development Split):* `36/40` (`90.0%`) strict automated answers — development material only.
  - *PART 10.1c (First Unseen 100q):* `100.0%` Complete R@10; exposed 6 generalization defects (`D1–D6`).
  - *PART 10.1d (Domain-Disjoint Unseen 100q, Pre-Patch):* `98.33%` Macro R@10; Deterministic `32/60` strict / `37/40` safe (`69/100` overall, `3.783 s` warm p95) vs Hybrid `34/60` strict / `35/40` safe (`69/100` overall, `31.867 s` warm p95, `+0` net LLM gain, `McNemar p = 1.0`); `A2` Turkish paraphrases `1/15`. Corrected offline interpretation of unsupported, contradicted, and uncertain claims is preserved in `docs/research-evaluation-history.md`; zero narrow `UNSUPPORTED` claims is not proof of complete factual safety.
  - *Final Safety Patch (Path B, `4eb09bca`):* Targeted regression and actual-model smoke verification only; **no new independent full 100-question benchmark rerun**.
- **Final Verification (`evidence/part-12-final-delivery/`):**
  - Deterministic model-free Pytest suite: `214 passed`, `150 subtests passed`, `7 deselected` (explicitly disclosed; not counted as passes).
  - Linux `libseccomp` network-isolation suite: `2 passed`.
  - Historical `5` actual-model tests: not rerun in PART 12 (explicitly disclosed).
  - `Bandit` high-severity static gate: `0` high findings.
  - Repository & git-history secret/integrity scanner (`scripts/check_repository_security.py --history`): `PASS`, `0` secret findings, `0` prohibited files, `0` mutated protected files.

---

## 6. Security, License, Provenance & Unresolved Blockers

- **Security & Trust Boundaries:** Documented in `docs/security-and-trust-boundaries.md` and `docs/security-release-gate.md`.
- **License & Provenance:** Owner-approved MIT (`LICENSE`) strictly scoped by `LICENSE-SCOPE.md` to newly authored code, synthetic fixtures, and original documentation. Excludes `legacy/sanitized/`, real institutional corpora, pretrained models (MIT / Apache-2.0 upstream terms), and third-party dependencies.
- **Definitive Release-Blocker Register & Manual User Steps:** See `docs/final-release-checklist.md` and `evidence/part-12-final-delivery/final-release-blocker-register.json`.
- **Physical Workstation Handoff:** See `docs/final-workstation-handoff.md`.
- **Technical Booklet Source Index:** See `docs/technical-booklet-index.md` and `evidence/part-12-final-delivery/final-project-handoff-index.json`.
