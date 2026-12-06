# Candidate B Revised Implementation Design (PART 10.1b Proposal)

## Motivation from PART 10.1a Empirical Evidence

PART 10.1a established three decisive empirical findings on the frozen PART 10 `development` split (`40` answerable + `20` negative) that reshape Candidate B before implementation in PART 10.1b:

1. **Monolithic bundle stuffing degraded every small model (`0.6B`, `1.7B`, `4B`), yet selection still requires compact condition/exception visibility:** On `Qwen/Qwen3-4B-GGUF:Q4_K_M`, concise `O3` with decomposed `"parts"` achieved `26/40` (`65.0%`, `23/30 = 76.7%` single-evidence, `40/40 = 100.0%` valid JSON), whereas monolithic `O4` (verbose sibling context + cross-references + joint polarity without `"parts"`) dropped to `15/40` (`37.5%`), `35/40` (`87.5%`) valid JSON, and `0/10` on `multi_evidence`.
2. **Joint multi-evidence selection remained a bottleneck across all evaluated models (`3/10` max on `O3`):** Even `Qwen3-4B` reached `23/30` (`76.7%`) on single-evidence categories (`direct 8/10`, `paraphrase 8/10`, `scope 7/10`) while stalling at `3/10` when selecting two evidence spans jointly from 7 candidates.
3. **No local `0.6B`–`4B` model achieved `>= 80%` raw abstention alone (`O6`: `0/20`, `4/20`, `7/20`), while the existing production verifier falsely rejected `84.6%–87.1%` of correct selections.**

> **Important Epistemic Boundary:** `Qwen/Qwen3-4B-GGUF:Q4_K_M` is accepted only as a **provisional development candidate**, not a fully qualified production model. Furthermore, **per-requirement selection with `Qwen3-4B` has NOT yet been experimentally evaluated** (`M2-A` was screened only on `Qwen3-0.6B`; `Qwen3-4B` was evaluated only on joint `O3`, `O4`, and `O6`). Treating per-requirement `Qwen3-4B` decomposition as a hypothesis to be measured in PART 10.1b is mandatory.

## Revised Decoupled Four-Stage Candidate B Architecture

### Stage 1 — High-Recall Retrieval & Linguistically Aware Turkish Question Decomposition
- Retain `D-shallow` hybrid FAISS + BM25 retrieval (`40/40` Recall@10 proven in PHASE 04).
- Upgrade question decomposition (`requirements(analyze(q))`) to address the previously identified Turkish linguistic limitations:
  - Multi-clause coordination and subordination (`ve`, `ile`, `ancak`, `fakat`, `halinde`, `durumunda`, `hariç`)
  - Agglutinative Turkish morphology, case suffixes, and possessive/deontic verb suffixes (`-malı/-meli`, `-abilir/-ebilir`, `-maz/-mez`)
  - Implicit subjects across coordinated clauses and parenthetical/exception qualifiers
  - Explicit detection of Turkish yes/no interrogative particles (`mı/mi/mu/mü`) and negation markers so polarity classification is triggered accurately without false triggers on non-yes/no questions.

### Stage 2 — Scope-Aware Concise Evidence Selection (Retaining Conditions & Exceptions)
- Use `Qwen/Qwen3-4B-GGUF:Q4_K_M` (provisional development candidate) or `Qwen/Qwen3-1.7B-GGUF:Q8_0` (lightweight CPU fallback) with neutral non-anchored candidate IDs and balanced multi-slot examples (eliminating the `M1` `"E1"` anchor bias).
- **Retain sufficient condition and exception information during selection:** Each candidate passed to Stage 2 must remain concise (avoiding monolithic `O4` token bloat) **while explicitly preserving** its article/clause header, subject/authority scope, applicable condition/exception qualifiers, and effective-status summary so the selector does not pick a general rule when an exception or different scope applies.
- **Hypothesis for Multi-Requirement Decomposition & Combined Latency Accounting:**
  - For `multi_evidence` questions (`required_parts >= 2`), evaluate whether per-requirement selection improves over joint `3/10` in PART 10.1b.
  - Because $k$ sequential per-requirement calls multiply inference time by approximately $k$ (e.g., on 2 vCPUs, `Qwen3-4B` takes `~65.6 s` p50 for one `O3` call, so 2 sequential calls would exceed `130 s` without prompt-prefix caching or multi-core hardware), PART 10.1b must budget and measure **combined end-to-end request latency** (`retrieval + k * selection + polarity + verification`) and enforce hard total request deadlines.

### Stage 3 — Deterministic Post-Selection Scope-Bundle Expansion (Complementary, Not a Substitute)
- **Post-selection scope expansion is NOT a substitute for scope-aware candidate selection.** Stage 2 must already see concise condition/exception cues to pick the right provision.
- After Stage 2 selects candidate span(s), Stage 3 deterministically attaches the full legal bundle needed for Stage 4 verification and grounded answer presentation:
  - Document title, document version, effective-date interval (`effective_from`, `effective_to`), and lifecycle status (`ACTIVE` / `AMENDED` / `REPEALED`)
  - Full article/paragraph header, sibling clauses containing linked conditions or exceptions, and resolved cross-referenced provisions within the same document family.

### Stage 4 — Dedicated Yes/No Polarity + Independent Hybrid Factual Verifier
- **Dedicated Yes/No Polarity Pass:** Triggered **only** when Stage 1 identifies a Turkish yes/no question (`mı/mi/mu/mü`), operating on the selected scope bundle with balanced examples (`AFFIRMATIVE` / `NEGATIVE` / `UNCERTAIN`).
- **Independent Hybrid Factual Verifier (Requiring Positive Factual Support):**
  - **Hard deterministic gates:**
    1. Citation integrity & exact source-span existence
    2. **Effective-date interval validity:** Verify that `as_of` falls within the provision's applicable effective-date interval (`effective_from <= as_of` and `(effective_to is None or as_of <= effective_to)`) and that the version is not repealed/superseded as of `as_of` — **never** by testing equality `effective_on == as_of`
    3. Numerical/unit consistency (e.g., `iş günü` vs `takvim günü`, durations, percentages, credit/ECTS thresholds)
    4. Subject, authority, and scope consistency (e.g., `Senato` vs `Fakülte Yönetim Kurulu`, undergraduate vs graduate)
    5. Exception and contradiction check against the expanded sibling/cross-reference clauses
  - **Positive factual support requirement:** Verification must require **positive factual support** (explicit entailment/grounding demonstrating that the cited provision actually establishes the claimed rule, authority, unit, and condition for each required part), **not** merely dense embedding similarity or the absence of explicit contradiction. This closes the `O6` adversarial/unsupported gap while eliminating the legacy verifier's `84.6%–87.1%` false-rejection rate caused by brittle exact lexical overlap.

## Runtime & Security Plan for PART 10.1b

- Production `LocalGeneration` remains Safetensors-only until PART 10.1b formally specifies:
  - Canonical GGUF artifact descriptor schema with pinned revisions, byte sizes, and authoritative SHA-256 digests
  - Persistent worker lifecycle with kernel-enforced `libseccomp` `deny_worker_network` (and prompt-prefix caching to control combined multi-call latency)
  - Latency profiling on target deployment hardware (multi-core CPU workstation), noting that 2-vCPU cloud VM latency (`65.6 s` p50 for a single `4B` call) cannot meet the `8 s` p95 production target without hardware scaling or runtime optimization.

## Scope Guard

This document is a **design proposal** for PART 10.1b. No production code in `src/rag_chatbot/` was modified in PART 10.1a. Implementation requires explicit user authorization.
