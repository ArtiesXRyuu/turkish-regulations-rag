# Changelog

## 0.9.0.dev0

- Add a 120-question synthetic Turkish regulations benchmark with separate development and locked partitions.
- Measure matched CPU retrieval, reranking and grounded generation with frozen profiles and per-question evidence.
- Record independent annotation review as pending and publish reproducibility scripts and the experimental latency budget.
- Preserve PHASE 04 Oracle-Context diagnostic evidence and SHA-256 manifest under `evidence/oracle-diagnostics/phase-04/`.
- Execute PART 10.1a controlled model-selection and task-reformulation diagnostics (`M0`–`M4`) comparing `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B-GGUF:Q8_0`, and `Qwen/Qwen3-4B-GGUF:Q4_K_M` on the frozen PART 10 development split without modifying production `src/rag_chatbot/`.
- Publish revised decoupled Candidate B implementation design (`docs/candidate-b-implementation-design.md`) and model-selection decision (`docs/model-selection-part-10-1a.md`, verdict `CONDITIONAL`, release gate `BLOCKED`).
- Implement opt-in PART 10.1b decoupled Candidate B architecture (`candidate-b-v1`): unified Turkish question analysis (`question_analysis.py`), high-recall scope-aware evidence bundles with 1-hop cross-references and neutral `S1..Sk` context packing (`evidence_bundles.py`), independent positive-support factual verifier and grounded polarity resolver (`factual_verification.py`), and persistent seccomp-isolated local GGUF worker over pinned `llama.cpp b13019` (`grounded/gguf_runtime.py`, `grounded/candidate_b.py`) integrated across `AnswerService`, CLI, and Gradio UI while preserving `grounded-v1` (`Qwen/Qwen3-0.6B`) as default.
- Record controlled PART 10.1b development experiments (`E1`–`E6`), preserved raw `E4`/`E6` JSONL records with SHA-256 manifest and protocol provenance (`experiment-records/`), corrected separated metrics & abstention taxonomy, deterministic-BERT vs LLM contribution audit, real `Qwen3-1.7B-GGUF:Q8_0` end-to-end verification across `AnswerService`/CLI/Gradio UI, hardened counterfactual/polarity/conflict/seccomp/deadline fixes, and single hardened 60-question rerun (`36/40` strict automated provisional pending human review, `46/46 = 100.0%` individual claim support, `20/20 = 100.0%` deliberate negative safety, `6/7` overall / `6/6` answered polarity, `p50=12.56 s`, `p95=15.72 s` > `8.0 s` `B10B-24 NOT_MET`, PART 10.1c verdict `CONDITIONAL`, release gate `BLOCKED`).
- Execute PART 10.1c frozen unseen generalization benchmark (`data/evaluation/part-10-1c/`, `docs/fresh-benchmark-part-10-1c.md`, `evidence/fresh-benchmark-part-10-1c/`): froze merged application/config SHA-256 (`5ba12f46`), authored genuinely new 20-document (TXT/PDF/DOCX/XLSX) corpus and 100 unseen Turkish questions (`0` historical overlaps, `max_q_jaccard=0.2143`, `max_doc_jaccard=0.1311`), ran matched Profile A (Deterministic BERT Extractive, 0 LLM calls) vs Profile B (Hybrid `Qwen3-1.7B-GGUF:Q8_0`, 62 LLM calls, seccomp `network_denied=True`) with complete untruncated JSONL records (`100.0%` Complete R@10; Profile A `38.33%` strict / `42.50%` safe vs Profile B `41.67%` strict / `67.50%` safe / `0` N4 false answers; statistically significant `+12` net LLM gain, `0` regressions, exact McNemar `p=0.000488`), documented 6 unseen generalization root causes, generated blinded review packages (`BLOCKED_NOT_PERFORMED`), and recorded **Option D (Hold at PART 10.1)** with **PART 11 `BLOCKED`** and PART 09 release gate `BLOCKED`.
- Execute PART 10.1d targeted generalization remediation and locked fresh validation (`docs/targeted-remediation-part-10-1d.md`, `data/evaluation/part-10-1d/`, `evidence/targeted-remediation-part-10-1d/`): preserved all historical PART 09–10.1c manifests read-only, built corrected independent evaluator (`scripts/diagnostics/evaluate_part_10_1d.py`), implemented format-independent PDF soft-wrap reassembly & XLSX logical row separation, clean single-line per-block citation rendering, typed Turkish multi-requirement decomposition, generalized typed active conflict screening (temperatures, frequencies, percentages, counts, durations, amounts, authorities, modalities), compositional positive relational verification, exception-aware polarity, future/undated dominance guard, dead-LLM-free hybrid routing, and direct actual-execution telemetry (`6/6` counterfactual defects eliminated, `14/14` format-invariance/metamorphic checks PASS, `193` deterministic tests + seccomp PASS, `0` Bandit high findings); froze revised application (`c97ec48e`) before isolated authoring of a brand-new domain-disjoint 20-doc/100-question municipal validation dataset (`max_q_jaccard=0.2812`); final fresh locked validation achieved `98.33%` Macro R@10 (`PASS`), `55/60` direct S4 delivery (`PASS`), `11/15` A / `12/15` B multi-evidence A3 (`PASS`), `0.0%` unsupported factual claims (`PASS`), `0` fabricated citations & eligibility bypasses (`PASS`), Profile A `8/11` targets (`32/60` strict, `37/40` safe `PASS`, `3.783 s` p95 `PASS`) vs Profile B `6/11` targets (`34/60` strict, `35/40` safe, `31.867 s` p95, net `+0` LLM gain, McNemar `p=1.0`); `A2` Turkish paraphrase verification (`1/15`) and human review (`BLOCKED_NOT_PERFORMED`) keep production release gate `BLOCKED`.
- Apply PART 10.1d Path B final bounded safety patch (`4eb09bca`, merged via PR #13 `cc6c0f4c`, `docs/audit-summary-part-10-1d-pr13.md`, `docs/final-safety-patch-part-10-1d.md`, `evidence/final-safety-patch-part-10-1d/`): resolved `F-01` prompt-injection publication and unverified polarity override in both execution profiles, hardened `F-02`–`F-10` evaluation/config/scanner items, added explicit opt-in `DETERMINISTIC_EXTRACTIVE` CLI and Gradio UI configuration (`configs/generation-part-10-1d-deterministic-research.yaml`), passed Ubuntu + Windows CI (`366` automated tests, `0` Bandit high findings), and received `ACCEPT` within `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE` scope.
- Complete PART 11 final technical documentation, reproducible local demonstration, and portfolio preparation (`README.md`, `docs/architecture.md`, `docs/installation.md`, `docs/research-evaluation-history.md`, `docs/security-and-trust-boundaries.md`, `docs/testing-and-reproducibility.md`, `docs/portfolio-and-interview.md`, `docs/technical-booklet-index.md`, `evidence/part-11-demo/`): documented end-to-end architecture with 5 Mermaid diagrams, Linux/Windows installation & exact pinned model hashes, strict provenance separation across all research phases, security & trust boundaries, verified zero-LLM `DETERMINISTIC_EXTRACTIVE` BERT+FAISS CLI and loopback Gradio UI demos (`6` actual rendered screenshots, `0` external network requests), and registered `evidence/part-11-demo/` while freezing `evidence/final-safety-patch-part-10-1d/` in `scripts/check_repository_security.py`. Keep repository `PRIVATE`, version `0.9.0.dev0`, and PART 09 release gate `BLOCKED`.
- Complete PART 12 final private research prototype delivery, repository integrity audit, and project closure (`docs/final-delivery.md`, `docs/final-release-checklist.md`, `docs/final-workstation-handoff.md`, `docs/research-prototype-release-notes.md`, updated `docs/technical-booklet-index.md`, `evidence/part-12-final-delivery/`): verified merged PR #14 (`9314472a`), `git fsck --full`, all 5 historical SHA-256 manifests (`36+28+38+19+16` files), PART 11 acceptance reconciliation, definitive 3-category release-blocker register, original `REL01`–`REL03` + `P12-01`–`P12-18` acceptance matrix, and froze `evidence/part-11-demo/` while registering `evidence/part-12-final-delivery/` in `scripts/check_repository_security.py`. Preserve `PRIVATE` visibility, `0.9.0.dev0`, no `v1.0.0` tag, and `BLOCKED` production/public release gate.

## 0.8.0.dev0

- Add pinned Pytest, security tools, profile reproducibility and local regression evidence.
- Harden local descriptor reads, model artifact pinning, request parsing and optional Linux worker networking.
- Document unresolved filesystem confinement, platform scope and release gates.

## 0.7.0.dev0

- Add a loopback-only Turkish Gradio interface over the shared grounded answer service.
- Render validated citations and approved corpus metadata with explicit readiness.
- Bound queue admission, deny uploads and file routes, and disable history, telemetry and public sharing.

## 0.6.0.dev0

- Add an opt-in pinned CPU generation worker and a synthetic Turkish answer command.
- Verify source-bound propositions and citations independently of model output.
- Record separate diagnostic and frozen generation evaluations while preserving PART 06.8 evidence.

## 0.5.4.dev0

- Verify reviewed safetensors downloads, support bounded official CDN byte ranges, and reuse complete snapshots.
- Benchmark actual CPU embeddings with native FAISS, BM25 and a matched reranking candidate pool.
- Add an opt-in structured evidence decision with scoped source units, local NLI, and hard CLI model-worker deadlines.
- Freeze a separate 60-question synthetic control and preserve historical results and license files.

## 0.5.3.dev0 — Part 06.7

- Add the opt-in span-v3 evidence profile with general Turkish suffix handling, scoped question-language removal, structured table-container handling and two bounded administrative concept equivalences.
- Remediate all eleven PART 06.6 control false abstentions while preserving the development result and all observed unsafe abstentions.
- Freeze and execute a new 36-question control once. It retained 10/10 safe abstentions but delivered only 9/26 answerable source spans, so the 80% generalization target remains unmet.
- Verify official pinned model metadata and hashes and install the hash-locked CPU runtime. Actual weights remain blocked pending application of the observed `us.aws.cdn.hf.co` allowlist draft; I03 and H01 remain open.

## 0.5.2.dev0 — Part 06.6

- Add an opt-in span-v2 evidence policy with bounded Turkish paraphrases, structural qualifier handling, and explicit Word/Excel metadata inference.
- Add a separately frozen 26-question synthetic control set and bounded native FAISS/BM25 ablation tooling.
- Preserve 69 passing tests and the model-free baseline; record official pretrained embedding and reranker acquisition as blocked by active Cloud proxy policy.
- Reach 2/30 development false abstentions and 0.933 exact span recall. Retain the new-control 8/19 delivery result and 7/7 safe abstentions without post-result tuning.

## 0.5.1.dev0 — Part 06.5

- Verify Linux document parsing and native FAISS CPU with hashed optional profiles.
- Add an opt-in Turkish evidence policy with exact source spans and a frozen synthetic control set.
- Retain I03 and H01 as blocked pending execution with reviewed pretrained weights.

## 0.5.0 — Part 06 and Cloud transfer

- Added Turkish query processing, independently measured rankers, RRF score provenance, filtered evidence and optional reranker fallback.
- Preserved desktop runtime blockers and historical test results. Added repository-relative Cloud handoff and a stable scope for the existing approved synthetic fixture registry so its frozen index survives checkout relocation.
- Recorded Part 06.5 as planned. This private development transfer is separate from release.

## Earlier local parts

- Part 05 / 0.4.0: chunk strategies, stable source spans, provider boundary, cache, index compatibility and deterministic rebuild.
- Part 04 / 0.3.0: parser, source registry and eligibility policy.
- Part 03 / 0.2.0: offline synthetic baseline, BM25, test dense, RRF and source validation.
- Part 02 / 0.1.0: modular Python foundation and CLI.
- Part 01: source clearance and three reviewed historical snapshots.
