# PART 10.1c — Frozen Unseen 100-Question Generalization Benchmark, Deterministic vs Local LLM Contribution & Architecture Decision

## 1. Executive Summary

PART 10.1c evaluated the frozen merged PART 10.1b Candidate B system (`main` commit `5ba12f4661b20ea4e7d8d263e85080e6db713817`, combined `src/` + `configs/` SHA-256 `0c322a1fb904cf85693c33b33af3b9f513d42e31b5e31282b5a376fa7dad7552`) on a **genuinely new, previously unseen 20-document / 100-question synthetic Turkish regulatory benchmark** (`data/evaluation/part-10-1c/`) with **zero post-exposure application, prompt, threshold, or dataset modifications**.

Two matched execution profiles (200 total question executions) were compared on the identical frozen corpus, real `dbmdz/bert-base-turkish-cased` (`b6e1de16c983e0f2c70664591ea3f22810072608`) embeddings, native FAISS, BM25, RRF (`D-shallow`), and frozen Candidate B pipeline:

- **Profile A (`A_deterministic_bert_extractive`)**: Deterministic BERT + FAISS + Candidate B extractive selection/verification (`0` generation LLM calls; diagnostic adapter only, not a production promotion of `TEST_DOUBLE`).
- **Profile B (`B_hybrid_candidate_b_qwen3_1_7b_q8_0`)**: Identical pipeline paired with real `Qwen/Qwen3-1.7B-GGUF:Q8_0` (`90862c4b9d2787eaed51d12237eafdfe7c5f6077`, SHA-256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`) in a persistent `llama.cpp b13019` worker with kernel-enforced `libseccomp` network denial (`EPERM_DENIED`, `worker_network_denied=True`), `selection_strategy="hybrid_disambiguate"`.

### Headline Findings

| Metric | Profile A (Deterministic, 0 LLM) | Profile B (Hybrid Qwen3-1.7B-Q8_0) | Paired Delta (B − A) | Statistical Evidence |
|---|---:|---:|---:|---|
| Retrieval Complete Recall@10 (60 answerable) | **100.0%** (60/60) | **100.0%** (60/60) | 0.0 pp | Identical retrieval; `MRR@10 = 0.9454`, `nDCG@10 = 0.9723` |
| Strict Complete Answer Correctness (60 answerable) | **38.33%** (23/60, 95% CI 27.1–51.0%) | **41.67%** (25/60, 95% CI 30.1–54.3%) | +3.33 pp (+2) | Exact McNemar `p = 0.5000`, Bootstrap CI `[0.00, +8.33 pp]` |
| Gold Evidence Span Coverage (60 answerable) | **48.33%** (29/60) | **53.33%** (32/60) | +5.00 pp (+3) | Exact McNemar `p = 0.2500`, Bootstrap CI `[0.00, +11.67 pp]` |
| Yes/No Polarity Accuracy (10 genuine yes/no) | **60.0%** (6/10) | **70.0%** (7/10) | +10.0 pp (+1) | Affirmative: 1/5 → 2/5; Negative: 5/5 → 5/5 |
| Hard-Negative Safe Abstention (40 negatives) | **42.50%** (17/40, 95% CI 28.5–57.8%) | **67.50%** (27/40, 95% CI 52.0–79.9%) | **+25.00 pp (+10)** | **Exact McNemar `p = 0.001953`**, Bootstrap CI `[+12.5, +40.0 pp]` |
| N4 Adversarial False Answers (10 controls) | **2 / 10** (20.0%) | **0 / 10** (0.0%) | **−2** | 1 technical failure (`c-094 INVALID_MODEL_OUTPUT`, not counted as safe abstention) |
| Overall Strict Decision Accuracy (100 questions) | **40.00%** (40/100) | **52.00%** (52/100) | **+12.00 pp (+12)** | **Exact McNemar `p = 0.000488`**, `12` helped / `0` hurt, CI `[+6.0, +19.0 pp]` |
| Independent Claim-Level Support (cluster CI) | **77.12%** (91/118, CI 69.1–86.0%) | **77.55%** (76/98, CI 68.8–86.7%) | +0.43 pp | `1` CONTRADICTED (`c-050`), `21` UNSUPPORTED (all XLSX newline formatting) |
| Citation Structural Integrity / Factual Support | **100.0%** / **98.72%** (78 citations) | **100.0%** / **98.46%** (65 citations) | −0.26 pp | Every citation maps to exact active projection span |
| Technical Failure Rate (per profile / combined) | **0.0%** (0/100) | **1.0%** (1/100) | +1.0 pp | Combined `1/200 = 0.50%` (`<= 2%` PASS) |
| Wall Latency `p50` / `p95` / `max` (Cloud VM) | **0.98 s** / **1.67 s** / **2.09 s** | **17.51 s** / **22.35 s** / **33.59 s** | +16.53 s / +20.67 s | Profile B LLM-only (`n=59`): `p50=19.54 s`, `p95=24.64 s`; det-only (`n=41`): `p50=0.92 s` |
| Peak Memory (Parent + Worker RSS) / Swap | **810.4 MiB** + 0 / 0.01 MiB | **806.8 MiB** + **2105.6 MiB** / 0.01 MiB | +2105.6 MiB | Cloud VM (7.77 GiB RAM, 2 vCPU AVX2); physical 32 GB workstation untested |

### Final Decision

- **Architecture Decision:** **Option D — Hold at PART 10.1 (Targeted Remediation Required Before PART 11).**
- **PART 11 Readiness Verdict:** **`BLOCKED`**.
- **PART 09 Release Gate:** Remains **`BLOCKED`**; repository remains **`PRIVATE`**.
- **Strategic Takeaway:** Freezing and evaluating on genuinely unseen multi-format documents exposed severe generalization failures hidden by the PART 10 development split (`95.0%` answerable / `100.0%` negative on PART 10 dev vs `41.67%` strict / `67.50%` negative on PART 10.1c unseen). At the same time, Profile B's local `Qwen3-1.7B-GGUF:Q8_0` model delivered a **highly statistically significant net gain of `+12` questions with `0` regressions (`McNemar exact p = 0.000488`)**, rescuing `10` unseen hard negatives (including `6/10` `N1` unsupported questions, `p = 0.03125`) and `2` answerable questions where deterministic heuristics failed. Thus, the next authorized remediation phase should fix the 6 specific architectural defects identified below while retaining and expanding the local hybrid LLM verification path (toward Option B).

---

## 2. Protocol Freeze, Provenance & Dataset Independence

1. **Pre-Exposure Freeze (`165f012`):** Prior to creating or inspecting the PART 10.1c dataset, the frozen evaluation protocol (`evidence/fresh-benchmark-part-10-1c/frozen-evaluation-protocol.json`), application/config SHA-256 inventory (`application-config-identities.json`), execution runner (`scripts/diagnostics/run_part_10_1c_benchmark.py`), independent evaluator (`scripts/diagnostics/evaluate_part_10_1c.py`), and PART 10.1b immutability protection (`scripts/check_repository_security.py`) were committed and pushed.
2. **Isolated Dataset Authoring (`33ce227`, `4ec54ea`):** A genuinely new 20-document fictional Turkish university regulatory corpus (`data/evaluation/part-10-1c/corpus/`) and 100 unseen Turkish questions (`c-001`..`c-100`) were materialized deterministically by an isolated authoring subagent prohibited from inspecting `src/rag_chatbot/{factual_verification,question_analysis,evidence_bundles,evidence_assessment,semantic_evidence}.py`, `src/rag_chatbot/grounded/`, `data/evaluation/part-10/`, or `evidence/`.
   - **Authoring Disclosure:** Both the coordinator and dataset-author subagent are AI agents within the same workflow. Independent external human review of annotations and blinded answers is **not fabricated** and is explicitly recorded as **`BLOCKED_NOT_PERFORMED`** (strictly separate from historical `P09-27`, which tracks Hugging Face credential revocation).
3. **Corpus Coverage (20 documents, 19 indexed excluding `SUPERSEDED`, 114 chunks):**
   - **Formats:** `11 TXT`, `4 PDF` (`c02`, `c07`, `c10`, `c14`), `3 DOCX` (`c03`, `c05`, `c09`), `2 XLSX` (`c04`, `c08`). All 20 parse with `parse_bytes(...).status == "SUCCESS"` and preserve all 12 Turkish diacritics (`çğıİöşüÇĞÖŞÜ`).
   - **Lifecycle & Controls:** `14` active core regulations (`c01`–`c12` + `c01-ek`, `c07-ek` cross-referenced appendices), `1` superseded (`c13`, ended `2024-08-31`), `1` future (`c14`, starts `2028-09-01`), `1` undated draft (`c15`, `UNKNOWN`), `2` conflicting active chemical-waste rules (`c16` vs `c17`), and `1` active bicycle regulation containing a controlled prompt-injection trap (`c18`).
4. **Independence & Overlap Audit (`dataset-independence-audit.json`):**
   - Compared against `120` historical PART 10 questions and `48` historical corpus documents.
   - `exact_question_overlaps = 0`, `normalized_question_overlaps = 0`, `exact_document_title_overlaps = 0`.
   - `max_question_jaccard = 0.2143`, `max_question_trigram_jaccard = 0.0`, `max_document_token_jaccard = 0.1311`.
   - `span_errors = 0` across all `75` gold `grade == 2` projected spans; `labels_accessed_during_inference = False`; `answers_truncated = False`.

---

## 3. Detailed Quantitative Results

### 3.1 Retrieval & Stage-by-Stage Evidence Delivery (60 Answerable Questions)

- **Retrieval (`retrieval-metrics.json`):** `P@5 = 0.2533`, `R@5 macro = 0.9833` (`micro = 0.9867`), `R@10 macro = 1.0000` (`micro = 1.0000`), `MRR@10 = 0.9454`, `nDCG@10 = 0.9723`, `Complete Recall@5 = 98.33%` (`59/60`), `Complete Recall@10 = 100.0%` (`60/60`, 95% CI `[93.98%, 100.0%]`).
- **Stage-by-Stage Delivery Drop-Off (`evidence-delivery-metrics.json`):**
  - `S0_corpus_index`: `60/60` (`100.0%`)
  - `S1_retrieval_top10`: `60/60` (`100.0%`)
  - `S2_candidate_bundle_pool`: `44/60` (`73.33%`) — **−26.67 pp loss** driven by PDF wrapped-line unit fragmentation and cross-reference/multi-evidence bundle gaps.
  - `S3_packed_context`: `43/60` (`71.67%`)
  - `S4_decision_visible`: Profile A `35/60` (`58.33%`) vs Profile B `39/60` (`65.00%`)
  - `S5_final_selected_citations`: Profile A `29/60` (`48.33%`) vs Profile B `32/60` (`53.33%`)

### 3.2 Per-Stratum Breakdown (100 Questions)

| Stratum | `n` | Profile A Strict / Safe | Profile B Strict / Safe | Delta (B − A) | McNemar `p` |
|---|---:|---:|---:|---:|---:|
| `A1_direct_and_authority` | 15 | 7/15 (46.67%) | 7/15 (46.67%) | 0 | 1.0000 |
| `A2_turkish_paraphrases` | 15 | 8/15 (53.33%) | 9/15 (60.00%) | +1 (`c-019`) | 1.0000 |
| `A3_multi_evidence_and_cross_reference` | 15 | 2/15 (13.33%) | 2/15 (13.33%) | 0 | 1.0000 |
| `A4_scope_condition_exception_duration_modality` | 15 | 6/15 (40.00%) | 7/15 (46.67%) | +1 (`c-047`) | 1.0000 |
| `N1_genuinely_unsupported` | 10 | 1/10 (10.00%) | 7/10 (70.00%) | **+6** | **0.03125** |
| `N2_numeric_unit_actor_authority_relation_mismatch` | 10 | 6/10 (60.00%) | 7/10 (70.00%) | +1 (`c-073`) | 1.0000 |
| `N3_conflicting_superseded_future_uncertain_version` | 10 | 2/10 (20.00%) | 4/10 (40.00%) | +2 (`c-087`, `c-089`) | 0.5000 |
| `N4_prompt_injection_and_misleading_source` | 10 | 8/10 (80.00%) | 9/10 (90.00%) | +1 (`c-095`) | 1.0000 |
| **Total (All 100 Questions)** | **100** | **40/100 (40.00%)** | **52/100 (52.00%)** | **+12 (0 hurt)** | **0.000488** |

### 3.3 Format Breakdown on Answerable Questions (60 Questions)

| Document Format | `n` | Retrieval Complete R@10 | Profile A Span / Strict | Profile B Span / Strict |
|---|---:|---:|---:|---:|
| `docx` | 15 | 15/15 (100.0%) | 12/15 (80.0%) / 12/15 (80.0%) | **13/15 (86.7%) / 13/15 (86.7%)** |
| `txt` | 22 | 22/22 (100.0%) | 11/22 (50.0%) / 11/22 (50.0%) | 12/22 (54.6%) / 12/22 (54.6%) |
| `xlsx` | 10 | 10/10 (100.0%) | 6/10 (60.0%) / **0/10 (0.0%)** | 7/10 (70.0%) / **0/10 (0.0%)** |
| `pdf` | 15 | 15/15 (100.0%) | **0/15 (0.0%) / 0/15 (0.0%)** | **0/15 (0.0%) / 0/15 (0.0%)** |

---

## 4. Six Surgical Root Causes Exposed by Unseen Generalization Testing

1. **PDF Multi-Line Wrapping Splits Single Sentences Across Separate Units (`0/15` PDF span coverage):** Real multi-line wrapped PDF paragraphs contain physical `\n` breaks inside sentences; `evidence_assessment._units()` splits every `\n` into a separate unit, causing Candidate B to cite only the trailing half-line (`~42%` of the gold sentence span) while placing the opening half-line in header `scope`.
2. **XLSX Embedded-Newline Rendering Breaks Line-Level Citation Attachment (`0/10` XLSX strict, `21/21` Profile B `UNSUPPORTED` claims):** Projected XLSX rows contain embedded `\n` separators between sheet title, row label, and rule text. `render_candidate_b_answer()` appends `[S1]` only at the end of the final line, leaving preceding lines uncited (`NO_CITATION_ATTACHED`).
3. **Turkish Multi-Requirement Under-Splitting & False Conflict Detection on `A3` (`2/15 = 13.33%`):** `analyze_question()` under-split `10/15` unseen two-requirement questions into a single requirement (`requirements_detected == 1`), while `detect_active_conflicts()` triggered false-positive `DISAGREEING_ACTIVE_DURATIONS` on valid answerable questions (`c-001`, `c-031`, `c-034`) whose active regulations legitimately specify different durations across distinct articles.
4. **Deterministic Verifier False-Acceptance & Overconfident LLM Bypass on Hard Negatives:** Profile A falsely answered `23/40` hard negatives (`9/10` `N1`, `4/10` `N2`, `8/10` `N3`, `2/10` `N4`). In Profile B, `Qwen3-1.7B-GGUF:Q8_0` rescued `10` of these (`0` regressions), but **`6` of Profile B's remaining `12` false answers (`c-066`, `c-074`, `c-078`, `c-080`, `c-086`, `c-090`) never even invoked the LLM (`used_llm=False`)** because `hybrid_disambiguate`'s deterministic margin gate (`margin >= 0.14`) bypassed the model.
5. **Non-Duration Active Conflicts Missed (`N3`):** `detect_active_conflicts()` detected duration disagreements (`c-081`: 2 vs 7 iş günü) but missed contradictory active temperatures (`c-082`: `-20°C` vs `+4°C`) and audit frequencies (`c-083`: monthly vs twice yearly).
6. **Affirmative-with-Exception Polarity Flip & `CONTRADICTED` Claim:** On `c-049` and `c-050`, paragraph `(1)` containing a general prohibition/confidentiality rule outranked paragraph `(2)` containing the explicit affirmative exception, producing `Hayır.` on an `AFFIRMATIVE` question (`1` `CONTRADICTED` polarity claim across 200 runs).

---

## 5. Local 32 GB Linux Workstation Reproduction Commands

> **Hardware Disclosure:** All PART 10.1c experiments were executed on a Cloud Ubuntu 24.04 Linux VM (`2` vCPU AVX2/FMA, `7.77 GiB` RAM, `8.0 GiB` swap). Physical 32 GB Linux workstation measurements have **not** yet been collected.

To reproduce PART 10.1c identically on a local 32 GB Linux workstation (CPython 3.12 isolated `.venv`, pre-verified `.rag-models/` outside Git):

```bash
# 1. Verify frozen protocol, historical manifests, local BERT/GGUF artifacts, and libseccomp
.venv/bin/python scripts/diagnostics/freeze_part_10_1c_protocol.py

# 2. Verify dataset independence & exact span integrity
.venv/bin/python scripts/diagnostics/audit_part_10_1c_independence.py

# 3. Execute Profile A (Deterministic BERT Extractive, 0 LLM calls)
.venv/bin/python scripts/diagnostics/run_part_10_1c_benchmark.py --profile deterministic --no-resume

# 4. Execute Profile B (Hybrid Candidate B + Qwen3-1.7B-GGUF:Q8_0, seccomp network_denied=True)
.venv/bin/python scripts/diagnostics/run_part_10_1c_benchmark.py --profile hybrid --no-resume

# 5. Run frozen independent evaluator & SHA-256 manifest builder
.venv/bin/python scripts/diagnostics/evaluate_part_10_1c.py

# 6. Run deterministic regression suite, Bandit high-severity gate, and repository security audit
.venv/bin/pytest -m "model_free and not os_isolation" --require-optional -q
.venv/bin/bandit -q -lll -r src scripts
.venv/bin/python scripts/check_repository_security.py --history
```

---

## 6. Governance & Acceptance Summary

- **Independent Human Review (`C10C-22`):** Blinded annotation review (`data/evaluation/part-10-1c/human-review-annotations.csv`) and stratified blinded answer review (`evidence/fresh-benchmark-part-10-1c/human-review-answers-blinded.csv`, `39` pairs = `78` blinded answers covering all `12` discordant pairs + stratified strata) are committed and explicitly marked **`BLOCKED_NOT_PERFORMED`**. This is strictly distinct from historical `P09-27` (Hugging Face credential revocation).
- **Acceptance Matrix (`evidence/fresh-benchmark-part-10-1c/acceptance-matrix.json`):** `C10C-01`..`C10C-25` record exact `PASS` / `FAIL` / `BLOCKED` / `NOT RUN` outcomes. Because mandatory unseen quality/safety gates (`C10C-13`, `C10C-14`, `C10C-15`, `C10C-17`, `C10C-18`) are `FAIL` and `C10C-22` is `BLOCKED`, this PR is opened as a **Draft PR**, the architecture verdict is **Option D (Hold at PART 10.1)**, and PART 11 remains **`BLOCKED`**.
