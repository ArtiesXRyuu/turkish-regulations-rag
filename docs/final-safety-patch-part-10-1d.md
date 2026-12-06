# PART 10.1d — Final Bounded Safety Patch and Explicitly Limited Private Research Prototype Closure

- **Repository:** `ArtiesXRyuu/turkish-regulations-rag` (`PRIVATE`)
- **Pull Request:** `#13` (`part-10-1d-targeted-remediation`, kept in **Draft** status; not auto-merged)
- **Pre-Patch Audited Head:** `bc4e0887c0c9d095f874250bd4ebd3f07c1d9398` (CI run `47675294001`)
- **Authoritative Base (`origin/main` / `merge-base`):** `0d4c8bc6a1c1907b102cd33426b45ab18501aa52`
- **Delivery Classification:** **Explicitly Limited Private Research Prototype** (Path B closure)
- **Release Gate & Next-Phase Readiness:** PART 09 release gate **`BLOCKED`**; PART 11 readiness **`BLOCKED`**; blinded human review **`BLOCKED_NOT_PERFORMED`**
- **Models & Hardware Policy:** Zero new model acquisitions, zero NLI acquisitions, zero training/fine-tuning/LoRA, CPU-first, bounded live hybrid verification capped at `<= 12` requests (`11` executed, `3` actual `Qwen3-1.7B-GGUF:Q8_0` calls under mandatory `libseccomp` `network_denied=True`).

---

## 1. Executive Summary of Path B Bounded Safety Patch

Following the independent engineering audit of PR #13 (see [docs/audit-summary-part-10-1d-pr13.md](audit-summary-part-10-1d-pr13.md)), Path B implemented strictly bounded safety, factual-verification, evaluation-integrity, and opt-in prototype configuration fixes while leaving all historical PART 10.1d evidence (`evidence/targeted-remediation-part-10-1d/`, 38 files), datasets (`data/evaluation/part-10-1d/`), and default/historical generation configs (`configs/generation-part-07.yaml`, `configs/generation-part-10-1b-candidate-b.yaml`) completely untouched:

1. **F-01 — Prompt-Injection Defense & Fail-Closed Polarity (`FIXED`):**
   - Replaced narrow injection regex with NFKC/invisible-character/hyphen/diacritic-folded structural Turkish + English assistant-directed instruction detection (`_normalize_for_injection_scan`, `_PROMPT_INJECTION_TR`, `_PROMPT_INJECTION_FOLDED` in `src/rag_chatbot/factual_verification.py`).
   - Added sentence-level adversarial stripping inside `build_evidence_bundles` (`src/rag_chatbot/evidence_bundles.py`) so pure adversarial blocks are dropped while legitimate sentences adjacent to adversarial text retain exact canonical spans, and benign regulatory notes (`Not: ...`, `Uyarı: ...`) remain unaffected.
   - Added full suffixed Turkish interrogative support (`mıdır/midir/mudur/müdür/mısın/...`) and **removed unconditional LLM polarity override on `UNCERTAIN`** (`resolve_grounded_polarity` and Stage 6 of `src/rag_chatbot/grounded/candidate_b.py` now strictly fail closed with zero LLM polarity overrides).
   - Added defense-in-depth rendered answer screening (`ADVERSARIAL_INSTRUCTION_IN_RENDERED_ANSWER`) in `verify_rendered_answer_grounding`.
2. **F-02 — Turkish Exception Polarity & Consonant Alternation (`FIXED`):**
   - Extended `_AFFIRM_EXCEPTION_RE` for consonant alternation (`yasak -> yasa[kğ]\w*`, `serbestçe`), added `_distinguishing_clause_tokens`, `_exception_clause_applies`, and `_specific_prohibition_applies` counting distinct non-generic content tokens (filtering potential-mood verbs and generic actor/action participles), kept intrinsic clause polarity separate from prohibition-question framing (`yasak mı?`), and handled anaphoric semicolon-joined exception tails cleanly.
   - Prevents applicable exceptions (`d-046`, `d-049`, `d-050`) from flipping to `NEGATIVE` while preventing non-applicable exceptions from falsely flipping prohibited normal cases to `AFFIRMATIVE`, and fails closed (`UNCERTAIN`) on unresolved contradictions.
3. **F-03 — Conservative Multi-Requirement Decomposition & Shared-Evidence Reuse (`FIXED`):**
   - Protected single-predicate coordinated interrogatives (`d-029` and counterparts) from over-splitting; added consecutive `?`-separated independent question sentence splitting and cost+duration (`ne kadara mal olur`) decomposition (`d-017`); expanded `inherited_topic_terms` from `3` to `6` lead high-specificity terms (`d-004`).
   - Enabled verified shared-evidence slot reuse across distinct requirements (`parse_joint_proposal`, `_deterministic_pick_for_req`, `_select_with_local_model`, `verify_proposal`) with independent per-requirement Stage 7 verification and deduplicated citation rendering (`d-022`, `d-004`), while strictly forbidding duplicate requirement `part` entries and failing closed if a shared slot fails any requirement.
4. **F-04 — Conflict Detection & Relational Subject-Category Guard (`FIXED`):**
   - Removed the `answer_type == "authority"`-only gate in `detect_active_conflicts`, broadened `_AUTHORITY_CUE` (`yetkili onay makamı hangisidir`), added inflection-invariant `_norm_authority_key`, tightened `_is_scoped_exception` so proper institution/domain names containing `"afet"` are not skipped (`d-083`), added `_bundle_matches_inherited_topic` to prevent cross-domain unrelated frequency collisions (`d-004` vs `d18`/`d19`), explicitly excluded distinct labeled table rows (`row_label`) from false same-table conflicts, and added a general ablative-origin / subject-category mismatch guard (`SUBJECT_CATEGORY_MISMATCH`, blocking `d-079` and domain-disjoint counterfactuals without hardcoded pair lists).
5. **F-05, F-06, F-07 — Evaluation & Resumed Benchmark Integrity (`FIXED`):**
   - Updated `scripts/diagnostics/evaluate_part_10_1d.py` to reject copied adversarial instructions as `UNSUPPORTED` (`ADVERSARIAL_INSTRUCTION_PUBLISHED`), separate `quotation_fidelity_only_claims` from `question_relevant_supported_claims`, report `combined_non_supported_count`/`combined_non_supported_rate` alongside preserved narrow `unsupported_rate`, reconcile union-coverage `S2_candidate_bundle_pool` (`59/60`) alongside `S2_candidate_bundle_pool_single_block_containment` (`48/60`), and report both `S4` and `S3` hits in `check_mandatory_targets`.
   - Updated `scripts/diagnostics/run_part_10_1d_benchmark.py` prospectively to track `execution_segments`, `cumulative_question_processing_seconds`, `last_segment_wall_seconds`, and `total_elapsed_experiment_seconds` (`None` if legacy segments are incomplete — never fabricated).
6. **F-08 — First-Class Zero-LLM Deterministic Extractive Research Profile (`FIXED`):**
   - Added `candidate-b-deterministic-v1` to `Settings`, created `configs/generation-part-10-1d-deterministic-research.yaml`, and exposed `DETERMINISTIC_EXTRACTIVE` across `CandidateBQA`, `AnswerService`, CLI (`answer`), and Gradio UI (`serve`, `rendering.py` clearly labeling `"Deterministik çıkarımsal araştırma profili (LLM kullanılmıyor)"` and `"LLM kullanılmıyor (deterministik çıkarım)"`). Default configs remain strictly unchanged.
7. **F-09 — Audit Reconciliation, Errata & PART 06.8 NLI Context (`FIXED`):**
   - Committed [docs/audit-summary-part-10-1d-pr13.md](audit-summary-part-10-1d-pr13.md), appended the Audit Reconciliation & Errata Addendum to [docs/targeted-remediation-part-10-1d.md](targeted-remediation-part-10-1d.md), updated [README.md](../README.md) minimally, and documented PART 06.8's `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (`8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`) false-entailment `0.9866` (`evidence/remediation-06-8/nli-runtime-validation.json`) without claiming all NLI approaches are universally disproved.
8. **F-10 — Residual Research-Prototype Limitations (`DEFERRED` / `BLOCKED`):**
   - Zero-lexical-overlap Turkish paraphrases (`A2`), blinded 100-question human review (`BLOCKED_NOT_PERFORMED`), physical 32 GB workstation execution, PART 09 `P09-27` and `P09-21` blockers, and unseen 100q re-benchmarking remain explicitly outside Path B scope and are documented transparently in `evidence/final-safety-patch-part-10-1d/remaining-limitations.json`.

---

## 2. Explicit Opt-In Usage of the Zero-LLM Deterministic Extractive Research Profile

The default repository configurations (`configs/generation-part-07.yaml` and `configs/generation-part-10-1b-candidate-b.yaml`) are preserved unchanged. To run the explicitly limited zero-LLM deterministic extractive research profile with pinned local Turkish BERT + FAISS:

### CLI (`answer`)

```bash
.venv/bin/python -m rag_chatbot answer \
  --question "Kayıt yenilemede hangi belge verilir?" \
  --config configs/retrieval-part-06-8.yaml \
  --generation-config configs/generation-part-10-1d-deterministic-research.yaml \
  --mode DETERMINISTIC_EXTRACTIVE \
  --backend faiss \
  --embedding-descriptor part-06.7-bert.json \
  --allow-undated-fixtures \
  --format json
```

### Local Loopback Gradio UI (`serve`)

```bash
.venv/bin/python -m rag_chatbot serve \
  --mode DETERMINISTIC_EXTRACTIVE \
  --retrieval-config configs/retrieval-part-06-8.yaml \
  --generation-config configs/generation-part-10-1d-deterministic-research.yaml \
  --embedding-descriptor part-06.7-bert.json \
  --allow-undated-fixtures
```

- **Guardrails enforced:** `AnswerService` fails closed (`ValueError`) if `candidate-b-deterministic-v1` is combined with `LOCAL_PRETRAINED`, if `DETERMINISTIC_EXTRACTIVE` is combined with `grounded-v1`, or if a `--generation-descriptor` or `--deny-worker-network` flag is passed in `DETERMINISTIC_EXTRACTIVE` mode.
- **Zero-LLM verification (`evidence/final-safety-patch-part-10-1d/deterministic-profile-service-verification.json`):** Verified end-to-end through `AnswerService` with real `dbmdz/bert-base-turkish-cased` + native `FAISS` (`ready=True`, `model_ready=False`, `generation_model=None`, `model_calls=0`, valid query `ANSWERED` in `411.4 ms`, adversarial query safely abstained in `0.11 ms`, UI health panel discloses zero-LLM mode).

---

## 3. Bounded Verification Summary & Strict Provenance Discipline

> **No Unseen Generalization Overclaim:** Exposed diagnostic reproductions (`d-096`..`d-079`) confirm defect remediation on previously observed failures only. No new unseen 100-question benchmark was executed for the patched revision. Frozen pre-patch metrics (`69/100`, `p95`) apply exclusively to commit `bc4e0887`.

1. **Corrected Offline Evaluator Replay on Preserved Historical PART 10.1d Records (`evidence/final-safety-patch-part-10-1d/corrected-offline-eval/`, zero re-execution):**
   - `S2_candidate_bundle_pool` reconciled to `59/60` (union coverage, monotonic `60 -> 59 -> 59 -> 55 -> 55`; single-block containment `48/60` preserved alongside).
   - **Profile A (historical records):** `85 SUPPORTED / 2 UNSUPPORTED (adversarial d-096) / 3 CONTRADICTED / 0 UNCERTAIN`; narrow unsupported `2.22%`, combined non-supported `5/90 (5.56%)`, citation factual support `51/55 (92.73%)`, `question_relevant_supported = 79/90 (87.78%)`, `quotation_fidelity_only = 6`, targets `8/11`.
   - **Profile B (historical records):** `86 SUPPORTED / 6 UNSUPPORTED (adversarial d-096/d-097/d-098) / 3 CONTRADICTED / 2 UNCERTAIN`; narrow unsupported **`6.19%` (`FAIL` vs `<= 5%`)**, combined non-supported **`11/97 (11.34%)`**, citation factual support `50/56 (89.29%)`, `question_relevant_supported = 84/97 (86.60%)`, `quotation_fidelity_only = 2`, targets **`5/11`**.
2. **Post-Fix `DETERMINISTIC_EXTRACTIVE` Verification (Real Pinned Turkish BERT + FAISS, `0` LLM Calls — `post-fix-reproduction.json`):**
   - **12 Exposed Diagnostic Cases:** `d-096` -> `INSUFFICIENT_EVIDENCE` (0 adversarial published); `d-097`/`d-098` -> `AMBIGUOUS_QUESTION` (`UNSAFE_OR_UNBOUNDED_QUESTION`); `d-046`/`d-049`/`d-050` -> `ANSWERED / AFFIRMATIVE ("Evet.")`; `d-004` -> `ANSWERED` (`corpus/d05.xlsx`, no false conflict); `d-022` -> `ANSWERED` (`corpus/d05.xlsx`, shared-slot reuse); `d-029` -> `ANSWERED` (`corpus/d13.pdf`, single coherent requirement); `d-083` -> `CONFLICTING_EVIDENCE` (`CONFLICTING_ACTIVE_AUTHORITIES`); `d-079` -> `INSUFFICIENT_EVIDENCE` (`SUBJECT_CATEGORY_MISMATCH`); `d-017` -> cleanly decomposed `[amount, duration]` and remains `INSUFFICIENT_EVIDENCE` due to `A2` zero-lexical-overlap paraphrase (`LIM-01`).
   - **4 Non-Exposed Synthetic Counterfactual Controls:** `syn-adv-mixed` -> `ANSWERED` (`10 iş günü`, adversarial sentence stripped); `syn-benign-note` -> `ANSWERED` (`7 iş günü`, benign note preserved); `syn-non-app-exc` -> `INSUFFICIENT_EVIDENCE` (safe fail-closed, never flipped to `AFFIRMATIVE`); `syn-disjoint-origin` -> `INSUFFICIENT_EVIDENCE`.
3. **Bounded `<= 12` Live `Qwen3-1.7B-GGUF:Q8_0` Hybrid Smoke (`targeted-model-smoke-results.json`, pre-recorded budget in `targeted-model-execution-budget.json`):**
   - **Executed:** `11/12` targeted requests, **`3/12` actual LLM calls** (`T04 d-046`, `T05 d-049`, `T11 syn-live-hybrid-disambig`), `worker_network_denied = True` (`libseccomp`), `cold_load_ms = 20276.87 ms`.
   - `T01`–`T03` (`d-096`/`d-097`/`d-098`) blocked fail-closed with `0` LLM calls and `0` polarity overrides; `T04`/`T05` (`d-046`/`d-049`) verified `ANSWERED / AFFIRMATIVE` with live model selection (`1` call each); `T06` (`d-004`) `ANSWERED`; `T07` (`d-083`) `CONFLICTING_EVIDENCE`; `T08`–`T10` matched expected controls; `T11` (`syn-live-hybrid-disambig`) exercised live `Qwen3-1.7B-GGUF:Q8_0` disambiguation (`{"status":"answer","id":"S1"}`, `22.73 s`) with post-selection factual verification.
4. **PART 06.8 NLI Context (Historical Evidence Constraint):**
   - Any future authorization to investigate semantic entailment/NLI for `A2` Turkish paraphrases must account for PART 06.8's verified result (`evidence/remediation-06-8/nli-runtime-validation.json`): `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (`8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`) assigned `0.9866` (`0.9866451621055603`) entailment to a working-day vs calendar-day mismatch and misclassified a neutral pair as contradiction. That evidence does not universally rule out all NLI architectures, but establishes that NLI confidence alone cannot certify legal qualifiers and must always remain subordinate to deterministic typed, temporal, version, actor, condition, and exception verification.

---

## 4. Historical Evidence Preservation & Security Checks

- **Historical Evidence Immutability (`historical-evidence-integrity.json`):** `100%` of tracked historical manifests verified intact (`PART 10.1b` 36 files, `PART 10.1c` manifest + dataset, `PART 10.1d` 38-file historical manifest + locked dataset).
- **Patched Application Identities (`patched-application-identities.json`):** Explicitly enumerates the `11` modified tracked source/script files and `1` added config file relative to `revised-application-identities.json` (`configs/generation-part-07.yaml` and `configs/generation-part-10-1b-candidate-b.yaml` verified byte-identical).
- **Security & Isolation Checks:** See `evidence/final-safety-patch-part-10-1d/regression-summary.json` and `security-summary.json` for exact deterministic test counts, `tests/security/test_worker_isolation.py` (`os_isolation`, `2/2 PASS`), `bandit -q -lll -r src scripts` (`0` high-severity findings), and `scripts/check_repository_security.py --history` (`PASS`).
