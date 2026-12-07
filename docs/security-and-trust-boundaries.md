# Security, Privacy, Trust Boundaries, and Responsible Use

- **Project Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`
- **Historical repository visibility:** `PRIVATE` at prototype delivery; current GitHub hosting is `PUBLIC` (`ArtiesXRyuu/turkish-regulations-rag`). This does not authorize redistribution or production deployment.
- **Production & Public-Release Security Gate:** **`BLOCKED`** (see `evidence/testing-security/release-security-gate.json`)

---

## 1. Security Controls Implemented

### 1.1 Local-Only Execution & Private Governance
- **Offline Inference:** Interactive CLI and UI execution sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_HUB_DISABLE_TELEMETRY=1`, loading local snapshots strictly with `local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True`, and `token=False`. No source document or user question is transmitted to an external inference API.
- **Synthetic Document Governance:** Only approved synthetic test fixtures reside in the repository (`corpus_profile: SYNTHETIC_TEST_ONLY`). Raw university regulation corpora, personal data, backups, credentials, virtual environments, and model caches (`.rag-models/`) are excluded from Git.
- **Loopback-Only UI & Disabled Sharing:** `src/rag_chatbot/ui/server.py` binds exclusively to `127.0.0.1`, sets `share=False`, disables Gradio analytics, FastAPI telemetry, and run history, denies non-loopback Python sockets in the UI process, validates `Host`/`Origin` headers against the configured loopback address, and applies an ASGI route allowlist rejecting Gradio upload, file-serving, remote proxy, MCP, and admin endpoints.

### 1.2 Untrusted-Data Treatment & Prompt-Injection Safeguards
- **Data vs. Instruction Separation:** Retrieved document text and user questions are treated as untrusted data. In `DETERMINISTIC_EXTRACTIVE` mode, no generative LLM processes source text at all. In optional hybrid mode, `Qwen3-1.7B-GGUF:Q8_0` receives only neutral `S1..Sk` slots and may return only a bounded JSON slot ID (`{"status":"answer","id":"S1"}`), never free-form legal prose or unverified yes/no polarity overrides.
- **Multi-Layer Screening (`F-01`):**
  1. `question_analysis.py` + `factual_verification.py`: NFKC normalization, invisible Unicode character stripping (`\u200b`–`\u202e`, `\ufeff`, `\u00ad`), hyphen/slash spacing, ASCII diacritic folding, and structural Turkish/English assistant-directed injection detection (`is_adversarial_prompt_injection`).
  2. `evidence_bundles.py`: drops pure adversarial units, strips embedded adversarial sentences while preserving adjacent legitimate sentences with exact canonical offsets (`_strip_embedded_adversarial_sentences`), and filters `scope` and `sibling_qualifiers`.
  3. `factual_verification.py`: `resolve_grounded_polarity` fails closed on `UNCERTAIN` (zero LLM polarity overrides), and `verify_rendered_answer_grounding` re-screens rendered output before publication (`ADVERSARIAL_INSTRUCTION_IN_RENDERED_ANSWER`).
- **Residual Limitation (No Universal Immunity Claim):** Rule-based structural screening remediates the audited bypass mechanisms (`F-01`) and synthetic obfuscation controls, **not** every conceivable unseen adversarial paraphrase. Do not rely on this system as universally prompt-injection-immune.

### 1.3 Source-Span, Artifact, Runtime, and Worker Integrity
- **Source-Span & Citation Integrity:** Every emitted citation is checked against the canonical document projection, version ID, active temporal window `[effective_from, effective_to)`, and independent per-requirement factual verification (`verify_proposal`). UI source cards HTML-escape all dynamic text and suppress external links for synthetic sources.
- **Model & Runtime Artifact Pinning:** `src/rag_chatbot/model_inventory.py`, `src/rag_chatbot/grounded/inventory.py`, and `src/rag_chatbot/grounded/gguf_runtime.py` verify exact file sizes and SHA-256 digests before loading any safetensors snapshot, GGUF model, or `llama.cpp b13019` shared library (17 pinned `.so` files + 6 symlinks).
- **Safe Archive Extraction:** `safe_stage_extract_tar` stages tarballs in a private temporary directory and rejects path traversal (`..`), absolute paths, duplicate entries, hardlinks, devices, FIFOs, and escaping symlinks before atomic publication.
- **Network-Denied Generation Worker (Linux):** Optional `LOCAL_PRETRAINED` GGUF inference runs in a spawned `ModelWorker` communicating over OS pipes with mandatory Linux `libseccomp` network denial (`deny_worker_network` returning `EPERM` on network sockets). If `libseccomp` cannot be applied, startup fails closed (`WORKER_ISOLATION_UNAVAILABLE`) and never falls back to an unrestricted worker.
- **Bounded Lifetimes & Deadlines:** Worker load timeouts (`60 s`), per-request deadlines (`timeout_seconds`), UI queue caps (`concurrency=1`, `waiting_requests` cap), and bounded question lengths (`<= 600` chars) prevent runaway CPU resource exhaustion.

### 1.4 Supply Chain, Static Analysis, and Historical Evidence Protection
- **Hash-Locked Dependencies:** All staged `requirements-*.txt` files enforce `--only-binary=:all: --require-hashes` from official PyPI and the official PyTorch CPU index.
- **Static Security Gate:** `bandit -q -lll -r src scripts` runs in Linux CI with **0 high-severity findings**.
- **Repository & History Scanner:** `scripts/check_repository_security.py --history` validates every tracked JSON file, scans all tracked files and all reachable Git history blobs for secret patterns (HF/GitHub/AWS/OpenAI tokens, private keys, signed URLs, bearer headers) and prohibited paths/extensions (`.env`, `.rag-models/`, `.safetensors`, `.gguf`, `.faiss`, `.pkl`), and enforces git-diff immutability over all historical evidence directories (`PART 09`, `PART 10`, `PART 10.1a`, `PART 10.1b`, `PART 10.1c`, `PART 10.1d`, and Path B `evidence/final-safety-patch-part-10-1d/`).

---

## 2. Explicitly Preserved Unresolved Security and Release Blockers

| Blocker ID | Status | Technical Scope and Boundary |
|---|---|---|
| **`P09-21`** | **`BLOCKED`** | **OS-level filesystem confinement is NOT implemented.** Linux `libseccomp` network denial blocks network syscalls in the optional generation worker, **not** arbitrary filesystem reads by native process code (`Landlock` returned `ENOSYS` and unprivileged user namespaces were restricted on the Cloud kernel). Never confuse worker network denial with full OS filesystem sandboxing. |
| **`P09-27`** | **`BLOCKED`** | **Historical Hugging Face credential revocation remains unverified.** A plaintext token existed in the original pre-migration academic notebook archive (excluded from Git). Revocation can only be confirmed by the account owner in Hugging Face token settings. |
| **`D10D-28`** | **`BLOCKED`** | **Independent blinded human benchmark review (`BLOCKED_NOT_PERFORMED`).** 200 blinded responses are packaged, but no human legal/domain adjudication has been executed. |
| **Corpus Rights & Privacy** | **`BLOCKED`** | Real university or municipal regulation ingestion requires documented copyright/redistribution clearance, PII screening, and separate authorization. |
| **Non-Loopback / CSP Hardening** | **`BLOCKED`** | The pinned Gradio client requires inline script/expression evaluation on loopback; any multi-user or non-loopback deployment would require independent CSP, authentication, and network-architecture review. |
| **Unmet Product Quality Targets** | **`BLOCKED`** | Frozen historical benchmarks did not meet strict complete answer (`>= 48/60`), abstention precision (`>= 80%`), or citation factual support (`>= 95%`) targets, driven largely by zero-lexical-overlap Turkish paraphrases (`A2`). |

---

## 3. User-Facing Limitations and Responsible Use Notice

> **Important Notice for Demonstrators and Reviewers:**
>
> 1. **Research Prototype Only:** This application is an explicitly limited private research prototype (`EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`). It is **not** a production legal adviser, certified compliance tool, or official university information service.
> 2. **Synthetic Demonstration Corpus:** Interactive CLI and Gradio demonstrations operate solely over approved fictional Turkish test documents (`KURGUSAL TEST BELGESİ`), not real university regulations.
> 3. **Incomplete or Incorrect Answers Remain Possible:** Answers may be incomplete or miss relevant provisions. A structurally valid citation (`[S1]`) guarantees traceability to an exact span in the indexed text, **not** complete legal interpretation or semantic sufficiency.
> 4. **Conservative Abstention & Paraphrase Limits:** The system frequently abstains (`INSUFFICIENT_EVIDENCE`) on questions a human reader could answer, especially when everyday Turkish paraphrases share zero lexical stems with the regulation text (`A2`).
> 5. **Independent Legal Verification Required:** Effective dates, superseded revisions, institutional exceptions, and legal applicability must always be verified directly against authoritative official publications.
> 6. **Evaluation Boundary:** The latest safety-patched revision (`PART 10.1d` Path B) received targeted regression, offline evaluator replay, and bounded smoke verification, **not** a new independent 100-question benchmark.
> 7. **Prohibited Reliance:** Do **not** rely on outputs from this prototype for real legal, academic-standing, financial, or administrative decisions.
