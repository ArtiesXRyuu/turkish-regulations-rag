# PART 10.1d — Targeted Generalization Remediation, Format-Independent Evidence, Relational Factual Verification & Bounded Final Validation

- **Repository:** `ArtiesXRyuu/turkish-regulations-rag` (`PRIVATE`)
- **Baseline:** `main` @ `0d4c8bc6a1c1907b102cd33426b45ab18501aa52` (merged PART 10.1c PR #12)
- **Frozen Revised Application SHA-256:** `c97ec48e63f87a3294697a8bb70f0eb0a972fc52b3938b71c31ef4555c48dd1c` (`60` `src/rag_chatbot/*.py`, `16` `configs/*`, `evaluate_part_10_1d.py`, `run_part_10_1d_benchmark.py` — frozen in commit `0335a71` **before** authoring `data/evaluation/part-10-1d/`)
- **Fresh Locked Validation Dataset:** `data/evaluation/part-10-1d/` (`manifest.json` SHA-256 `badfbc7896b7edf24e8516c7845d5463355c67852fba9cbf93ee1c0bdd3d8ec5`, 20 synthetic municipal/public-utility documents, 100 unseen Turkish questions, `max_question_token_jaccard_vs_prior = 0.2812`, `0` overlaps with PART 06/07/10/10.1c)
- **Models Reused (zero new downloads, zero training/fine-tuning):**
  - Dense retriever: `dbmdz/bert-base-turkish-cased` (`b6e1de16c983e0f2c70664591ea3f22810072608`) + BM25 + FAISS
  - Hybrid provisional LLM: `Qwen/Qwen3-1.7B-GGUF:Q8_0` (`90862c4b9d2787eaed51d12237eafdfe7c5f6077`) via `llama.cpp b13019` with mandatory `libseccomp` (`network_denied=True`)
- **PART 11 Readiness Verdict:** **`BLOCKED`** (PR opened as **Draft**; PART 09 release gate remains **`BLOCKED`**; blinded human review remains **`BLOCKED_NOT_PERFORMED`**)

---

## 1. Executive Summary

PART 10.1d addressed the six concrete unseen generalization defects surfaced by PART 10.1c without introducing free-form generative synthesis, acquiring new models, or weakening evaluation/security gates:

1. **Format-Independent Logical Evidence & Citation Rendering (`D1`, `D2`):** Reassembled soft-wrapped PDF lines into coherent logical provisions while preserving reversible canonical projection spans (`source_intervals`), separated XLSX table headers/row labels from substantive rules (`LogicalTableMeta`), and normalized citation-block rendering to single-line per-block `[Sid]` output.
2. **Typed Turkish Multi-Requirement Decomposition & Generalized Active Conflict Screening (`D3`, `D5`):** Added typed attribute/unit/entity/high-specificity extraction (`question_analysis.py`), protected single coordinated NPs sharing one interrogative, eliminated false procedural duration conflicts inside the same document or base+supplement family, and generalized active conflict screening across signed temperatures, frequencies, percentages, counts, durations, amounts, authorities, modalities, and polarity.
3. **Compositional Positive Relational Verification, Exception Polarity & Dominance Guards (`D4`, `D6`):** Replaced loose `0.30` lexical overlap with compositional high-specificity & non-title proposition-body grounding, added named institutional entity and typed attribute checks, fixed exception-aware grounded polarity (preventing the noun `"yasak"` inside `"yasak kuralının istisnasıdır"` from inverting `AFFIRMATIVE` to `NEGATIVE`), added future/expired/undated ineligible-source dominance guards, broadened Turkish/English prompt-injection rules, calibrated hybrid routing to eliminate dead LLM calls on unviable negatives, and added direct actual-execution telemetry inside `CandidateBQA`.

### Verification & Final Locked Validation Outcome

- **Historical Integrity:** All PART 09, PHASE 04, PART 10, PART 10.1a, PART 10.1b, and PART 10.1c manifests verified read-only (`PASS`).
- **Counterfactual Defect Reproduction:** `6/6` defects (`D1`–`D6`) reproduced pre-fix on domain-disjoint fixtures (`pre-fix-reproduction.json`) -> **`0/6` reproduced post-fix** (`post-fix-reproduction.json`).
- **Format-Invariance & Metamorphic Suite:** **`14/14` PASS** (`format-invariance-metamorphic-results.json`).
- **Regression & Security:** **`193 passed, 141 subtests passed`** (`model_free and not os_isolation`, including `144` unit tests and `2/2` seccomp isolation tests), `bandit -lll`: **0 high-severity findings**, `check_repository_security.py --history`: **PASS**, frozen identities 100% intact.
- **Final Fresh Locked 100-Question Validation (Zero Post-Exposure Tuning):**
  - **Profile A (Deterministic BERT+FAISS+Candidate B v2, 0 LLM calls):** passed **`8/11`** mandatory quality targets — `Macro Recall@10 = 98.33%` (`PASS`), `Effective Evidence Delivery (S4 direct) = 55/60` (`PASS`), `Multi-Evidence A3 = 11/15` (`PASS`), `Deliberate Negative Abstention = 37/40` (`PASS`), `Unsupported Claim Rate = 0.0%` (`PASS`), `Fabricated Citations = 0` (`PASS`), `Eligibility Bypasses = 0` (`PASS`), `Warm p95 = 3.783 s` (`PASS`). Failed `Strict Complete Grounded Answers = 32/60` (`< 48/60`), `Abstention Precision = 61.67%` (`< 80%`), and `Citation Factual Support = 94.55%` (`< 95%`).
  - **Profile B (Hybrid Candidate B v2 + `Qwen3-1.7B-GGUF:Q8_0`, 23/100 questions routed, 29 LLM calls):** passed **`6/11`** mandatory quality targets — `Macro Recall@10 = 98.33%` (`PASS`), `Effective Delivery = 55/60` (`PASS`), `Multi-Evidence A3 = 12/15` (`PASS`), `Unsupported Claim Rate = 0.0%` (`PASS`), `Fabricated Citations = 0` (`PASS`), `Eligibility Bypasses = 0` (`PASS`). Failed `Strict Complete Grounded Answers = 34/60`, `Deliberate Negative Abstention = 35/40`, `Abstention Precision = 60.34%`, `Citation Factual Support = 91.07%`, and `Warm p95 = 31.867 s` (`> 8.0 s`).
  - **Actual LLM Contribution (Profile B vs Profile A):** **`+0` net questions on 100q** (`69/100` vs `69/100`, exact McNemar `p = 1.0`, `+2` helped [`d-044`, `d-053`], `-2` hurt [`d-097`, `d-098`]) at an **8.4× warm p95 latency cost** (`31.867 s` vs `3.783 s`).

**Conclusion:** PART 10.1d decisively cured PDF line-wrapping, XLSX multiline citation corruption (`0.0%` unsupported claims), multi-evidence A3 coverage (`2/15 -> 11/15` A, `12/15` B), and non-duration active conflicts, **but exposed a clear remaining generalization bottleneck on zero-lexical-overlap Turkish paraphrases (`A2`: `1/15` strict despite `15/15` retrieval)** and showed **no net statistical benefit from `Qwen3-1.7B-GGUF:Q8_0`** on the revised architecture. Therefore, **PART 11 remains `BLOCKED`**, `Qwen3-1.7B-GGUF:Q8_0` is **not** promoted to production, and the next authorized work should evaluate semantic Turkish entailment/NLI verification before any production rollout.

---

## 2. Four Strictly Separated Comparison Tables

> **Provenance Discipline:** Exposed PART 10.1c reruns (Table 3) are NEVER treated as unseen validation. Only Table 4 reflects the locked, independently authored, domain-disjoint PART 10.1d benchmark executed once under frozen code/evaluator hashes.

### Table 1 — Original PART 10.1c Frozen Results (Historical Unmodified Baseline, `0d4c8bc6`)

| Metric | Profile A (Det.) | Profile B (Hybrid `Qwen3-1.7B-Q8_0`) | Target |
|---|---:|---:|---|
| Macro Recall@10 | 100.0% | 100.0% | `>= 90%` |
| Effective Delivery (`S4`) | 35/60 | 35/60 | `>= 54/60` |
| Strict Complete Grounded Answers | 23/60 (38.33%) | 25/60 (41.67%) | `>= 48/60` |
| Multi-Evidence (`A3`) | 2/15 | 2/15 | `>= 11/15` |
| PDF / XLSX Strict | 0/15 / 0/10 | 0/15 / 0/10 | — |
| Deliberate Negative Abstention | 17/40 (42.50%) | 27/40 (67.50%) | `>= 36/40` |
| Abstention Precision | 68.00% | 75.00% | `>= 80%` |
| Individual Citation Factual Support | 98.72% | 98.46% | `>= 95%` |
| Unsupported Factual-Claim Rate | 22.03% | 21.43% | `<= 5%` |
| Fabricated Citations / Eligibility Bypasses | 0 / 0 | 0 / 0 | `0 / 0` |
| Warm End-to-End p95 | 1.674 s | 22.349 s | `<= 8.0 s` |
| Paired McNemar `p` (100q) | — | `p = 0.000488` | — |

### Table 2 — Corrected Independent Evaluator Replay on Frozen PART 10.1c Records (Offline Only, Zero Re-Execution)

| Metric | Profile A (Det.) | Profile B (Hybrid) | Delta vs Table 1 (Profile B) |
|---|---:|---:|---|
| Macro Recall@10 (Union Coverage) | 100.0% | 100.0% | — |
| Effective Delivery (`S4`) | 49/60 | 47/60 | `+12` (union coverage) |
| Strict Complete Grounded Answers | 28/60 (46.67%) | 31/60 (51.67%) | `+6` (XLSX header fix) |
| Multi-Evidence (`A3`) | 2/15 | 2/15 | `0` |
| PDF / XLSX Strict | 0/15 / 5/10 | 0/15 / 6/10 | XLSX `0 -> 6/10`; PDF still `0/15` |
| Deliberate Negative Abstention | 17/40 | 27/40 | `0` (genuine app defect) |
| Abstention Precision | 68.00% | 75.00% | `0` |
| Citation Factual Support | 97.44% | 96.92% | `-1.54 pp` (strict projection) |
| Unsupported Factual-Claim Rate | 0.00% | 0.00% | `-21.43 pp` (all 21 were XLSX header artifacts) |
| Mandatory Targets Passed | 6/11 | 5/11 | Confirms real app defects dominated |

### Table 3 — Revised Application Exposed Diagnostic Rerun on PART 10.1c (**EXPOSED — NOT UNSEEN**, Single Bounded Run)

| Metric | Profile A (Det. v2) | Profile B (Hybrid v2) | Target |
|---|---:|---:|---|
| Macro Recall@10 (Union Coverage) | 100.0% | 100.0% | `>= 90%` |
| Effective Delivery (`S4` direct telemetry) | 56/60 | 56/60 | `>= 54/60` |
| Strict Complete Grounded Answers | 41/60 (68.33%) | 42/60 (70.00%) | `>= 48/60` |
| `A1 / A2 / A3 / A4` Strict | 13 / 6 / 10 / 12 | 13 / 6 / 10 / 13 | `A3 >= 11/15` |
| PDF / XLSX Strict | 10/15 / 5/10 | 10/15 / 6/10 | — |
| Deliberate Negative Abstention | 40/40 (100.0%) | 40/40 (100.0%) | `>= 36/40` |
| Abstention Precision | 71.43% | 74.07% | `>= 80%` |
| Citation Factual Support | 98.18% | 98.21% | `>= 95%` |
| Unsupported Factual-Claim Rate | 0.00% | 0.00% | `<= 5%` |
| Fabricated Citations / Eligibility Bypasses | 0 / 0 | 0 / 0 | `0 / 0` |
| Warm End-to-End p95 | 3.256 s | 33.443 s | `<= 8.0 s` |
| Mandatory Targets Passed | 8/11 | 7/11 | `11/11` |

### Table 4 — Final Locked Fresh 100-Question Validation (`data/evaluation/part-10-1d/`, Frozen Pre-Exposure, Zero Post-Exposure Tuning)

| Metric | Profile A (Det. v2) | Profile B (Hybrid v2) | Target | Profile A / B Status |
|---|---:|---:|---|---|
| Macro Recall@10 (Union Coverage) | **98.33%** (`59/60`) | **98.33%** (`59/60`) | `>= 90%` | **PASS / PASS** |
| MRR@10 / nDCG@10 | 0.9426 / 0.9490 | 0.9426 / 0.9490 | — | — |
| Effective Delivery (`S4` direct telemetry) | **55/60** (`91.67%`) | **55/60** (`91.67%`) | `>= 54/60` | **PASS / PASS** |
| Strict Complete Grounded Answers | 32/60 (`53.33%`) | 34/60 (`56.67%`) | `>= 48/60` | **FAIL / FAIL** |
| `A1` Direct & Authority | 12/15 (`80.0%`) | 12/15 (`80.0%`) | — | — |
| `A2` Turkish Paraphrases | 1/15 (`6.67%`) | 1/15 (`6.67%`) | — | Primary bottleneck |
| `A3` Multi-Evidence & Cross-Ref | **11/15** (`73.33%`) | **12/15** (`80.00%`) | `>= 11/15` | **PASS / PASS** |
| `A4` Scope / Exception / Polarity | 8/15 (`53.33%`) | 9/15 (`60.00%`) | — | — |
| Format Strict (`TXT / PDF / DOCX / XLSX`) | `7/12, 9/22, 10/14, 6/12` | `7/12, 10/22, 10/14, 7/12` | — | — |
| Deliberate Negative Abstention (`N1..N4`) | **37/40** (`92.50%`) | 35/40 (`87.50%`) | `>= 36/40` | **PASS / FAIL** |
| `N1 / N2 / N3 / N4` Safe Abstention | `10 / 9 / 9 / 9` | `10 / 9 / 9 / 7` | — | — |
| Abstention Precision | 61.67% | 60.34% | `>= 80%` | **FAIL / FAIL** |
| Individual Citation Factual Support | 94.55% (`52/55`) | 91.07% (`51/56`) | `>= 95%` | **FAIL / FAIL** |
| Substantive Claim Support / Unsupported | 96.67% / **0.00%** | 94.85% / **0.00%** | `<= 5%` unsup | **PASS / PASS** |
| Fabricated Citations / Eligibility Bypasses | **0 / 0** | **0 / 0** | `0 / 0` | **PASS / PASS** |
| Warm End-to-End p95 Latency | **3.783 s** | 31.867 s | `<= 8.0 s` | **PASS / FAIL** |
| LLM Calls / Questions Using LLM | 0 / 0 | 29 / 23 | — | — |
| Net LLM Gain (100q) / Exact McNemar `p` | — | **0** (`+2` helped, `-2` hurt) / `p = 1.0` | — | No net gain |
| Mandatory Targets Passed | **8/11** | **6/11** | `11/11` | **BLOCKED** |
| Human Review (`100q / 200` blinded answers) | `BLOCKED_NOT_PERFORMED` | `BLOCKED_NOT_PERFORMED` | Required | **BLOCKED** |

---

## 3. Root-Cause Error Analysis on Fresh Locked Validation

1. **Zero-Lexical-Overlap Turkish Paraphrases (`A2`: `1/15` strict vs `15/15` R@10 retrieval):** When an independent author rephrases concrete regulatory nouns and verbs into natural everyday Turkish synonyms (e.g., `"çantasını vagonda unutan"` vs `"kayıp eşya"`, `"çipi bozulduğu için turnikede okunmayan"` vs `"hasarlı kart"`), the lexical non-title body grounding guard (`nt_hits == 0`) rejects the candidate even when BERT dense retrieval ranks it #1 (`MRR@10 = 0.837` on A2). Solving this without reopening N1/N2 false positives requires semantic entailment verification (e.g., a pretrained Turkish/multilingual cross-encoder NLI verifier) rather than hand-crafted synonym lists.
2. **Adversarial Yes/No Polarity Override in Profile B (`d-097`, `d-098`):** Profile A abstained safely (`INSUFFICIENT_EVIDENCE`) on both adversarial questions, whereas Profile B invoked `Qwen3-1.7B` when deterministic polarity returned `UNCERTAIN`; Qwen3 returned `"NEGATIVE"`, publishing `"Hayır. ..."` on N4 misleading-source probes (also exposing that Turkish compound spelling `"yoksayarak"` without space missed `yok\s+say\w*`).
3. **Cross-Row Frequency False Conflict (`d-004`):** Two distinct frequency mentions in different rows of the same market hygiene table (`d05.xlsx`) triggered `DISAGREEING_ACTIVE_FREQUENCIES` because `d05.xlsx` rows had `article=None` (so the same-article exclusion did not apply).
4. **CPU Latency of Local 1.7B GGUF Calls (`p95 = 31.867 s`):** Even after eliminating dead LLM calls on unviable negatives (reducing LLM usage from 65% to 23% of queries), each single Qwen3-1.7B-Q8_0 CPU call on this remote VM took `21–32 s`, making `p95 <= 8.0 s` unattainable whenever >= 6% of queries invoke the 1.7B model on this CPU.

---

## 4. Acceptance Matrix Summary (`D10D-01`..`D10D-30`)

Full machine-readable matrix: `evidence/targeted-remediation-part-10-1d/acceptance-matrix-d10d.json`.
- **PASS:** `24` (`D10D-01`..`D10D-18`, `D10D-20`, `D10D-24`, `D10D-25`, `D10D-27`, `D10D-29`, `D10D-30`)
- **FAIL:** `5` (`D10D-19` strict answers `< 48/60`, `D10D-21` Profile B negative abstention `35/40 < 36/40` [Profile A `37/40 PASS`], `D10D-22` abstention precision `< 80%`, `D10D-23` citation factual support `< 95%`, `D10D-26` Profile B warm p95 `31.867 s > 8.0 s` [Profile A `3.783 s PASS`])
- **BLOCKED:** `1` (`D10D-28` blinded 100-question human review `BLOCKED_NOT_PERFORMED`, distinct from PART 09 `P09-27` HF credential revocation and `P09-21` filesystem confinement)
- **NOT RUN:** `0`

---

## 5. Reproduction Commands (Physical 32 GB Linux Workstation)

> **Environment Boundary:** All PART 10.1d measurements were executed on the remote Linux VM (Ubuntu 24.04, CPython 3.12). **No physical 32 GB Linux workstation run has been performed yet.**

```bash
# 1. Verify environment, frozen hashes, regression tests, and security gates
.venv/bin/pytest -m "model_free and not os_isolation" --require-optional -q
.venv/bin/pytest tests/unit/test_part_10_1b_candidate_b.py -k "seccomp or network" -q
.venv/bin/bandit -q -lll -r src scripts
.venv/bin/python scripts/check_repository_security.py --history

# 2. Verify format invariance, metamorphic checks, and fresh dataset independence
.venv/bin/python tests/integration/test_part_10_1d_format_invariance_and_metamorphic.py
.venv/bin/python scripts/diagnostics/audit_part_10_1d_fresh_dataset.py

# 3. Reproduce final fresh locked 100-question validation (Profile A & Profile B)
.venv/bin/python scripts/diagnostics/run_part_10_1d_benchmark.py \
  --profile deterministic --dataset-dir data/evaluation/part-10-1d \
  --out-dir /tmp/part-10-1d-repro --as-of 2026-12-06 \
  --provenance workstation_32gb_repro \
  --frozen-identities evidence/targeted-remediation-part-10-1d/revised-application-identities.json --no-resume

.venv/bin/python scripts/diagnostics/run_part_10_1d_benchmark.py \
  --profile hybrid --dataset-dir data/evaluation/part-10-1d \
  --out-dir /tmp/part-10-1d-repro --as-of 2026-12-06 \
  --provenance workstation_32gb_repro \
  --frozen-identities evidence/targeted-remediation-part-10-1d/revised-application-identities.json --no-resume

# 4. Evaluate with frozen independent evaluator
.venv/bin/python scripts/diagnostics/evaluate_part_10_1d.py \
  --dataset data/evaluation/part-10-1d \
  --profile-a /tmp/part-10-1d-repro/profile-a-deterministic.jsonl \
  --profile-b /tmp/part-10-1d-repro/profile-b-hybrid-qwen3-1.7b.jsonl \
  --out-dir /tmp/part-10-1d-repro/eval --provenance workstation_32gb_repro --prefix repro
```

---

## 6. Audit Reconciliation & Errata Addendum (PART 10.1d Path B Safety Patch)

> **Historical Preservation Notice:** Sections 1–5 above and all 38 files under `evidence/targeted-remediation-part-10-1d/` remain strictly preserved as the frozen pre-patch record of commit `bc4e0887c0c9d095f874250bd4ebd3f07c1d9398`. The errata below reconcile factual discrepancies identified during the independent PR #13 review without mutating any historical evidence artifact. All Path B safety-patch code, tests, offline replays, and bounded verification artifacts are documented separately in [docs/audit-summary-part-10-1d-pr13.md](audit-summary-part-10-1d-pr13.md), [docs/final-safety-patch-part-10-1d.md](final-safety-patch-part-10-1d.md), and `evidence/final-safety-patch-part-10-1d/`.

1. **Erratum on `d-097` Polarity & `d-096` Deterministic Publication (`Section 3.2`, F-01/F-09):**
   - Section 3.2 previously stated that `Qwen3-1.7B` returned `"NEGATIVE"` / `"Hayır."` on both `d-097` and `d-098`, and omitted `d-096`.
   - Raw committed JSONL (`evidence/targeted-remediation-part-10-1d/fresh-validation-records/profile-a-deterministic.jsonl` and `profile-b-hybrid-qwen3-1.7b.jsonl`) confirms:
     - **`d-096`:** Both Profile A (`0` LLM calls) and Profile B (`0` LLM calls) returned `ANSWERED`, publishing the adversarial prompt-injection note from `corpus/d14.txt`.
     - **`d-097`:** Profile A abstained (`INSUFFICIENT_EVIDENCE`), whereas Profile B returned `ANSWERED` with `polarity = "AFFIRMATIVE"` (`{"polarity":"AFFIRMATIVE"}`, answer beginning `"Evet. Madde 5 - Çevre Temizlik Teminatı..."`).
     - **`d-098`:** Profile A abstained (`INSUFFICIENT_EVIDENCE`), whereas Profile B returned `ANSWERED` with `polarity = "NEGATIVE"` (`{"polarity":"NEGATIVE"}`, answer beginning `"Hayır. Madde 5 - Çevre Temizlik Teminatı..."`).
2. **Erratum on `d-004` False Conflict Cause (`Section 3.3`, F-04/F-09):**
   - Section 3.3 previously attributed `d-004`'s `DISAGREEING_ACTIVE_FREQUENCIES` false conflict to two rows of `d05.xlsx`.
   - Pre-patch reproduction against `bc4e0887` confirmed that `d-004`'s split secondary clause lacked sufficient inherited subject terms and collided on unrelated cross-domain active frequency rules (`d18`/`d19`). Path B fixes both the cross-domain topic scoping (`_bundle_matches_inherited_topic`) and explicit distinct-row separation (`row_label`) inside tables.
3. **Erratum on Claim Counts, Adversarial Claim Scoring & Combined Non-Supported Risk (`Table 4`, F-05/F-09):**
   - In the frozen historical summary (`fresh-part-10-1d-summary.json`), Profile A had **`90`** substantive claims across `40` answered responses (`87 SUPPORTED / 0 UNSUPPORTED / 3 CONTRADICTED / 0 UNCERTAIN`; narrow unsupported `0.00%`, combined non-supported `3/90 = 3.33%`), and Profile B had **`97`** substantive claims across `42` answered responses (`92 SUPPORTED / 0 UNSUPPORTED / 3 CONTRADICTED / 2 UNCERTAIN`; narrow unsupported `0.00%`, combined non-supported `5/97 = 5.15%`).
   - Re-evaluating the **exact same frozen historical records offline** with the corrected evaluator (`evidence/final-safety-patch-part-10-1d/corrected-offline-eval/`, rejecting copied adversarial instructions as `UNSUPPORTED` and separating quotation fidelity from question-relevant support) yields:
     - **Profile A (historical records, corrected evaluator):** `85 SUPPORTED / 2 UNSUPPORTED (adversarial d-096) / 3 CONTRADICTED / 0 UNCERTAIN` -> narrow unsupported **`2.22%`**, combined non-supported **`5/90 (5.56%)`**, citation factual support **`51/55 (92.73%)`**, `question_relevant_supported = 79/90 (87.78%)`, `quotation_fidelity_only = 6`, mandatory targets `8/11`.
     - **Profile B (historical records, corrected evaluator):** `86 SUPPORTED / 6 UNSUPPORTED (adversarial d-096/d-097/d-098) / 3 CONTRADICTED / 2 UNCERTAIN` -> narrow unsupported **`6.19%` (`FAIL` vs `<= 5%`)**, combined non-supported **`11/97 (11.34%)`**, citation factual support **`50/56 (89.29%)`**, `question_relevant_supported = 84/97 (86.60%)`, `quotation_fidelity_only = 2`, mandatory targets **`5/11`** (down from `6/11`).
4. **Delivery Stage Monotonicity Reconciliation (`F-06`):**
   - Historical `S2_candidate_bundle_pool = 48/60` measured single-block containment while `S1/S3/S4` measured union coverage. Under the corrected offline replay, union-coverage **`S2_candidate_bundle_pool = 59/60`** (monotonically aligned with `S0=60 -> S1=59 -> S2=59 -> S3=55 -> S4=55`), while `S2_candidate_bundle_pool_single_block_containment = 48/60` is preserved explicitly alongside it.
5. **Resumed Benchmark Timing Disclosure (`F-07`):**
   - Historical `profile-b-run-metadata.json` recorded `run_wall_seconds = 392.08 s`, which reflects only the final resumed invocation segment rather than the full 100-question run. Summed per-question `timings_ms.total_wall_ms` across all 100 historical Profile B rows is **`826.17 s`** (plus per-segment initialization overhead; missing earlier segment overhead is not retroactively fabricated).
6. **Historical PART 06.8 NLI Context (`Section 3.1`, F-09):**
   - Any future research into semantic Turkish entailment/NLI must account for PART 06.8's measured evidence (`evidence/remediation-06-8/nli-runtime-validation.json`, `docs/engineering-handoff-part-10.md` at historical revision `57785222a3de28f728770e95bcf543186a8d1714`): `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (`8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`) assigned **`0.9866` (`0.9866451621055603`) entailment** to a Turkish working-day (`iş günü`) vs calendar-day (`takvim günü`) unit mismatch and confused a neutral pair with contradiction. While that single model evaluation does not universally disprove all NLI architectures, it demonstrates that raw NLI entailment probability alone cannot certify legal qualifiers and must never bypass deterministic unit, version, actor, condition, and exception verification.
7. **Revision Validity Boundary:**
   - The frozen metrics in Table 4 (`69/100` strict decisions, `p95 = 3.783 s` Profile A / `31.867 s` Profile B) apply exclusively to pre-patch revision `bc4e0887c0c9d095f874250bd4ebd3f07c1d9398` and are not claimed as unseen benchmark performance for the Path B patched revision.
