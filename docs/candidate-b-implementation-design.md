# Candidate B Revised Implementation Design (PART 10.1b Proposal)

## Motivation from PART 10.1a Empirical Evidence

PART 10.1a established three decisive architectural constraints that reshape Candidate B before implementation in PART 10.1b:

1. **Monolithic bundle selection hurts every small model (`0.6B`, `1.7B`, `4B`):** On `Qwen3-4B`, concise `O3` with decomposed `"parts"` achieved `26/40` (`65.0%`, `23/30 = 76.7%` single-evidence, `100%` valid JSON), whereas monolithic `O4` (stuffed sibling context + cross-references + polarity without `"parts"`) dropped to `15/40` (`37.5%`) and `0/10` on `multi_evidence`.
2. **Joint multi-evidence selection is a universal bottleneck (`3/10` max on `O3`):** Even `Qwen3-4B` reaches `76.7%` on single-evidence questions (`direct 8/10`, `paraphrase 8/10`, `scope 7/10`) yet stalls at `3/10` when asked to pick two evidence spans jointly from 7 candidates.
3. **No local 0.6B–4B model achieves `>= 80%` raw abstention alone (`O6`: `0/20`, `4/20`, `7/20`), while the existing production verifier falsely rejects `84.6%–87.1%` of correct selections.**

## Revised Decoupled Four-Stage Candidate B Architecture

### Stage 1 — High-Recall Retrieval & Requirement-Decomposed Candidate Pool
- Keep `D-shallow` hybrid FAISS + BM25 retrieval (`40/40` Recall@10 already proven in PHASE 04).
- Decompose multi-part questions into explicit requirements (`parts = [r.question for r in requirements(analyze(q))]`).
- Build a compact, non-overlapping candidate set (`top-k` per requirement, concise literal propositions + article/document header) without injecting long sibling/cross-reference blocks during initial selection.

### Stage 2 — Per-Requirement Concise Evidence Selection (No Example-ID Anchoring)
- Use `Qwen/Qwen3-4B-GGUF:Q4_K_M` (preferred) or `Qwen/Qwen3-1.7B-GGUF:Q8_0` (lightweight fallback) with neutral non-anchored candidate IDs and balanced multi-slot examples (eliminating the `M1` `"E1"` anchor bias).
- For `multi_evidence` (`required_parts >= 2`), evaluate each decomposed requirement in an independent concise selection pass (leveraging `Qwen3-4B`'s `76.7%` single-evidence accuracy) and merge selected spans deterministically.

### Stage 3 — Deterministic Post-Selection Scope-Bundle Expansion
- **After** candidate selection, deterministically attach:
  - Document title, version, and effective status (`ACTIVE` / `REPEALED` / `AMENDED` relative to `as_of`)
  - Article header, paragraph scope, sibling conditions/exceptions in the same article/paragraph
  - Resolved cross-referenced provisions (e.g., `"1 inci madde"` within the same document family)
- This preserves full legal scope without polluting Stage 2 selection attention.

### Stage 4 — Dedicated Polarity Classifier + Independent Hybrid Factual Verifier
- **Dedicated Yes/No Polarity Pass:** Triggered **only** when the question is a Turkish yes/no question (`mı/mi/mu/mü`), receiving **only** the selected scope bundle (proven `6/7 = 85.7%` even on `0.6B` in `M2-D` when balanced examples are used).
- **Hybrid Factual Verifier (Replacing Brittle Lexical Overlap):**
  - Hard deterministic gates (zero false positives on negatives):
    1. Citation integrity & span existence
    2. Temporal/effective-date validity (`effective_on == as_of`, rejecting repealed/future provisions)
    3. Numerical/unit consistency (e.g., `iş günü` vs `takvim günü`, percentages, ECTS/credit counts)
    4. Subject/authority/scope consistency (e.g., `Senato` vs `Yönetim Kurulu`, undergraduate vs graduate)
    5. Contradiction/exception check against expanded sibling clauses
  - Semantic entailment / support verification on the selected bundle (decoupled from brittle exact stem matching that caused `84.6%–87.1%` false rejections in the legacy verifier).

## Runtime & Security Plan for PART 10.1b

- Production `LocalGeneration` remains Safetensors-only until PART 10.1b formally specifies:
  - Canonical GGUF artifact descriptor schema with pinned revisions, byte sizes, and authoritative SHA-256 digests
  - Persistent worker lifecycle (eliminating per-call process startup overhead) with kernel-enforced `libseccomp` `deny_worker_network`
  - Latency profiling on target deployment hardware (4–8 CPU cores or workstation RAM), noting that 2-vCPU cloud VM latency (`65.6s` p50 for `4B`) cannot meet the `8s` p95 target without hardware scaling or persistent KV/prompt caching.

## Scope Guard

This document is a **design proposal** for PART 10.1b. No production code in `src/rag_chatbot/` was modified in PART 10.1a. Implementation requires explicit user authorization.
