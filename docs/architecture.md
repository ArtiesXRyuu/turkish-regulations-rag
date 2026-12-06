# System Architecture and Design Reference

- **Project Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`
- **Package Version:** `0.9.0.dev0` (`turkish-regulations-rag`, Python 3.12)
- **Preferred Research Demonstration Profile:** `DETERMINISTIC_EXTRACTIVE` (`configs/generation-part-10-1d-deterministic-research.yaml`, `candidate-b-deterministic-v1`) — active local Turkish BERT embeddings + native FAISS + BM25 + Weighted RRF + deterministic evidence verification, **zero generation-model calls**
- **Experimental Hybrid Profile:** `LOCAL_PRETRAINED` (`configs/generation-part-10-1b-candidate-b.yaml`, `candidate-b-v1`) — optional bounded evidence disambiguation with `Qwen/Qwen3-1.7B-GGUF:Q8_0` over pinned `llama.cpp b13019` inside a `libseccomp` network-denied worker
- **Preserved Legacy Default Profile:** `grounded-v1` (`configs/generation-part-07.yaml`, `Qwen/Qwen3-0.6B`) — retained unchanged for backward compatibility with PART 07–09 contracts

> **Scope Distinction:** This document describes the **actual implemented runtime architecture** in `src/rag_chatbot/`. It does not depict unimplemented services, external APIs, or production deployment infrastructure. The system is an explicitly limited private research prototype, not a production legal-advice service.

---

## 1. System Context and Component Responsibilities

The application answers Turkish regulatory questions locally over approved synthetic fixtures (`TXT`, `PDF`, `DOCX`, `XLSX`) while enforcing source-span traceability, temporal/effective-status eligibility, active conflict screening, positive factual verification, and fail-closed abstention.

### 1.1 Overall Component Architecture

```mermaid
flowchart TD
    User["Local Researcher (CLI or Loopback Browser)"]
    CLI["CLI Entrypoint (src/rag_chatbot/cli.py)"]
    UI["Loopback Gradio UI (src/rag_chatbot/ui/server.py)"]
    SecUI["ASGI Route & Origin Guards (src/rag_chatbot/ui/security.py)"]
    Service["Shared AnswerService (src/rag_chatbot/grounded/service.py)"]
    Ingest["Document Parsers & Registry (document_parsers.py, ingestion.py)"]
    Index["Article Chunker & Dual Index (advanced_chunks.py, index_lifecycle.py)"]
    BERT["Local Turkish BERT Encoder (dbmdz/bert-base-turkish-cased)"]
    FAISS["Native FAISS Dense Index (vectorstore.py)"]
    BM25["Stdlib BM25 Sparse Index (retrieval.py)"]
    Ret["Hybrid Retrieval Engine & Weighted RRF (retrieval_engine.py)"]
    QA["CandidateBQA Orchestrator (grounded/candidate_b.py)"]
    QAn["Turkish Question Analysis (question_analysis.py)"]
    EB["Scope-Aware Evidence Bundles (evidence_bundles.py)"]
    FV["Independent Factual Verifier (factual_verification.py)"]
    Worker["Optional Spawned ModelWorker + libseccomp (model_worker.py, gguf_runtime.py)"]

    User --> CLI
    User --> SecUI
    SecUI --> UI
    CLI --> Service
    UI --> Service
    Ingest --> Index
    Index --> BERT
    BERT --> FAISS
    Index --> BM25
    Service --> Ret
    Ret --> FAISS
    Ret --> BM25
    Service --> QA
    QA --> QAn
    QA --> EB
    QA --> FV
    QA -. "Optional hybrid disambiguation only" .-> Worker
    Worker -. "Strict JSON slot proposal" .-> FV
```

### 1.2 Package and Module Structure (`src/rag_chatbot/`)

| Layer | Modules | Responsibilities |
|---|---|---|
| **CLI & Config** | `cli.py`, `__main__.py`, `config.py`, `schemas.py`, `synthetic.py`, `pipeline.py` | Root CLI subcommand dispatch (`18` commands), config validation, deterministic SHA-256 JSON digests, legacy baseline orchestration |
| **Document Intake & Parsing** | `acquisition.py`, `document_input.py`, `document_parsers.py`, `document_structure.py`, `ingestion.py`, `ingestion_cli.py`, `corpus.py`, `preprocessing.py` | Plain-file validation (rejecting symlinks/devices), URL/host normalization, TXT/PDF/DOCX/XLSX parsing, canonical text projection, structural article/paragraph/clause/table extraction, source registry and eligibility enforcement |
| **Chunking, Embeddings & Index** | `chunking.py`, `advanced_chunks.py`, `embeddings.py`, `embedding_providers.py`, `vectorstore.py`, `index_lifecycle.py`, `indexing_corpus.py`, `indexing_cli.py`, `model_inventory.py` | Article-aware chunking (`500` chars / `50` overlap), local safetensors Turkish BERT loading (`local_files_only=True`), SHA-256 artifact verification, native FAISS inner-product index, deterministic index manifest validation |
| **Hybrid Retrieval** | `query_processing.py`, `retrieval.py`, `ranking.py`, `reranking.py`, `retrieval_engine.py`, `retrieval_cli.py`, `retrieval_evaluation.py`, `development_eval.py`, `evaluation/metrics.py` | Turkish query normalization/expansion, stdlib BM25 (`positive-idf-v1`), Weighted Reciprocal Rank Fusion (`RRF`), optional reranker interface (disabled by default on CPU), retrieval diagnostics |
| **Decoupled Evidence & Verification (Candidate B)** | `question_analysis.py`, `evidence_bundles.py`, `factual_verification.py`, `evidence_assessment.py`, `semantic_evidence.py`, `source_support.py` | Turkish question decomposition, typed attribute/unit/entity extraction, PDF soft-wrap reassembly & XLSX row-label separation, scope-aware evidence bundling, adversarial instruction stripping, active conflict screening, compositional positive factual verification, grounded polarity resolution |
| **Grounded Generation & Isolation** | `grounded/settings.py`, `grounded/service.py`, `grounded/candidate_b.py`, `grounded/pipeline.py`, `grounded/claims.py`, `grounded/prompts.py`, `grounded/cli.py`, `grounded/inventory.py`, `grounded/local_model.py`, `grounded/gguf_runtime.py`, `model_worker.py`, `worker_isolation.py`, `generation.py` | Profile validation (`grounded-v1`, `candidate-b-v1`, `candidate-b-deterministic-v1`), shared `AnswerService` lifetime, `CandidateBQA` pipeline, safe `llama.cpp b13019` tar staging & GGUF hash verification, spawned `ModelWorker`, Linux `libseccomp` network denial (`deny_worker_network`) |
| **Local Loopback UI** | `ui/server.py`, `ui/presentation.py`, `ui/rendering.py`, `ui/security.py`, `ui/settings.py` | Loopback-only Gradio `6.33.0` + Uvicorn server, ASGI route/origin/payload guards, HTML-escaped validated citation cards, Turkish status/mode/health panels |

---

## 2. Document Ingestion, Canonical Projection, and Dual Indexing

### 2.1 Ingestion and Indexing Flow

```mermaid
flowchart LR
    Raw["Approved Synthetic Files (TXT, PDF, DOCX, XLSX)"]
    Check["Plain-File & Limit Checks (document_input.py)"]
    Parse["Format Parsers (document_parsers.py)"]
    Proj["Canonical Source Projection & Block Offsets"]
    Struct["Turkish Structural Metadata (Madde, Fikra, Bent, Table/Row)"]
    Reg["Registry & Eligibility Policy (ACTIVE, SUPERSEDED, FUTURE, UNKNOWN)"]
    Chunk["Article-Aware Chunker (500 chars, 50 overlap)"]
    Dense["Pinned Turkish BERT (768-d, L2-normalized) -> Native FAISS"]
    Sparse["Turkish Token Normalization -> Stdlib BM25"]
    Idx["Immutable Index Snapshot (index_lifecycle.py)"]

    Raw --> Check --> Parse --> Proj --> Struct --> Reg --> Chunk
    Chunk --> Dense --> Idx
    Chunk --> Sparse --> Idx
```

### 2.2 Format-Specific Processing and Source-Span Mapping

1. **TXT:** Decoded strictly as UTF-8, normalized with Unicode NFKC, parsed into paragraphs while detecting Turkish regulatory hierarchy (`BÖLÜM`, `MADDE`, `EK MADDE`, `GEÇİCİ MADDE`, numbered paragraphs `(1)`, lettered clauses `a)`).
2. **PDF (`pdfplumber`):** Extracts text and tables per physical page while preserving `page` and `printed_label` metadata. Broken, encrypted (`locked.pdf`), and image-only (`scan.pdf`) PDFs fail closed during intake without executing OCR. Downstream, `evidence_bundles.py` reassembles soft-wrapped PDF lines (`normalize_soft_wrap`) into coherent logical provisions while storing reversible canonical intervals (`source_intervals`) so every citation traces back to exact character offsets.
3. **DOCX (`python-docx`):** Extracts paragraphs and table cells in document order with table identifiers and row/column coordinates.
4. **XLSX (`openpyxl`):** Reads worksheet rows with explicit `worksheet_name`, `row`, and `column` locations. In `evidence_bundles.py`, `LogicalTableMeta` separates worksheet titles, column headers, and row labels (`row_label`) from substantive rule cells so header text never corrupts factual claim rendering or creates false cross-row conflicts.
5. **Canonical Projection & Span Integrity:** Every document version is projected into one canonical text sequence; chunks and evidence units record `[start, end]` character offsets verified against the canonical projection before any citation is emitted.
6. **Dual Indexing:**
   - **Dense leg:** `dbmdz/bert-base-turkish-cased` (`b6e1de16c983e0f2c70664591ea3f22810072608`, 768-dim mean pooling, max 512 tokens, L2-normalized) indexed in native CPU `FAISS` (`IndexFlatIP`, cosine similarity via inner product).
   - **Sparse leg:** Standard-library BM25 (`stdlib-bm25-positive-idf-v1`) over Turkish-normalized tokens with suffix stripping and query expansion.
   - **Fusion:** Weighted Reciprocal Rank Fusion (`RRF`, constant `k=60`, weights `(0.3, 0.7)` dense/sparse in `configs/retrieval-part-06-8.yaml`). Neural reranking (`BAAI/bge-reranker-v2-m3`) remains `DISABLED` by default under the CPU latency policy.

---

## 3. Question-to-Answer Execution (`CandidateBQA`)

### 3.1 End-to-End Execution Pipeline

```mermaid
flowchart TD
    Q["User Question (Turkish, <= 600 chars)"]
    S0["Stage 0: Input Bounds & Adversarial Question Screening"]
    S1["Stage 1: Question Analysis & Conservative Decomposition (question_analysis.py)"]
    S2["Stage 2: Hybrid Retrieval (FAISS + BM25 + Weighted RRF)"]
    S3["Stage 3: Scope-Aware Evidence Bundling & Adversarial Stripping (evidence_bundles.py)"]
    S3b["Stage 3b: Temporal Eligibility & Active Conflict Screening (factual_verification.py)"]
    S4["Stage 4: Coverage-Aware Neutral Context Packing (S1..Sk)"]
    S5["Stage 5: Evidence Selection (Deterministic or Optional Hybrid Disambiguation)"]
    S6["Stage 6: Fail-Closed Grounded Polarity Pre-Check (0 LLM Polarity Overrides)"]
    S7["Stage 7: Independent Per-Requirement Positive Factual Verification"]
    S8["Stage 8: Extractive Rendering, Citation Assembly & Rendered Grounding Check"]
    Out["Validated Answer + Source Cards OR Safe Abstention"]

    Q --> S0 --> S1 --> S2 --> S3 --> S3b --> S4 --> S5 --> S6 --> S7 --> S8 --> Out
    S0 -. "Unsafe / Empty / Overlong" .-> Abst["Safe Abstention (0 Citations)"]
    S3b -. "Active Conflict / Ineligible / Undated" .-> Abst
    S6 -. "UNCERTAIN Polarity" .-> Abst
    S7 -. "Any Requirement Unverified" .-> Abst
    S8 -. "Grounding / Injection Violation" .-> Abst
```

### 3.2 Key Subsystems

- **Question Analysis (`question_analysis.py`):**
  - Performs Turkish-aware case folding (`İ -> i`, `I -> ı`), productive suffix stemming with consonant softening (`yasak/yasağın`, `başvurusundan -> başvur`), and polite-frame filtering so `"belirtir misiniz?"` is not misclassified as yes/no.
  - Recognizes full suffixed Turkish interrogatives (`mıdır/midir/mudur/müdür/mısın/mısınız/...`) and distinguishes negated predicates (`gerekmez mi?`) from noun phrases containing `"yasak"`.
  - Conservatively splits multi-requirement questions across consecutive `?`-separated sentences, coordinated clauses with distinct interrogatives/predicates, and cost+duration pairs while protecting single coordinated noun phrases and single-predicate coordinated interrogative modifiers (`"ne kadar arayla ve kaç dakika boyunca çalıştırılarak denenir?"`).
  - Extracts typed attributes (`duration`, `amount`, `authority`, `temperature`, `percentage`, `frequency`, `count`, `date_time`, `location_channel`, `polarity`, `procedure_action`), expected units (`working` vs `calendar` days), named institutional entities, high-specificity terms, and up to `6` inherited topic terms for secondary clauses.
- **Scope-Aware Evidence Bundles (`evidence_bundles.py`):**
  - Attaches governing article headers, sibling qualifiers (exceptions/conditions inside the same article/paragraph), and 1-hop internal cross-references (`"7 nci maddeye göre"`).
  - Applies NFKC/invisible-character/hyphen/diacritic-folded structural prompt-injection screening: pure adversarial units are dropped; legitimate sentences sitting adjacent to an adversarial sentence are salvaged only as clean contiguous spans with exact canonical offsets (`_strip_embedded_adversarial_sentences`), while benign regulatory notes (`Not: ...`, `Uyarı: ...`) remain intact.
- **Temporal Eligibility & Active Conflict Screening (`factual_verification.py`):**
  - Enforces half-open effective intervals `[effective_from, effective_to)` against `as_of`. Future-dated or superseded documents return `INELIGIBLE_SOURCE`; undated documents (`status=UNKNOWN`) return `UNCERTAIN_EFFECTIVE_STATUS` unless explicit synthetic fixture opt-in (`--allow-undated-fixtures`) is active (which adds an explicit Turkish caveat).
  - Screens active comparable rules for disagreements across signed temperatures, frequencies, percentages, counts, durations, amounts, inflection-normalized authorities (`_norm_authority_key`), modalities, and polarity, while excluding distinct table `row_label` entries, scoped exceptions (`afet halinde`), and cross-domain unrelated documents (`_bundle_matches_inherited_topic`).
- **Independent Positive Factual Verification (`factual_verification.py`):**
  - Every `(requirement, slot_id)` pair passes independent verification: (1) citation integrity & eligibility, (2) hard typed constraints (numbers, `iş günü` vs `takvim günü`, requested attribute/unit, modality, named institutional entities, actor/scope opposition, general ablative-origin/subject-category mismatch `SUBJECT_CATEGORY_MISMATCH`, distinct action/condition guards), (3) compositional non-title high-specificity concept grounding, and (4) predicate- and exception-scoped grounded polarity (`resolve_grounded_polarity`).
  - Multiple requirements may reuse a single compound evidence slot (`S1`) **only** when every requirement independently passes Stage 7 verification; duplicate citations are deduplicated only after all requirements verify.
- **Extractive Answer Rendering & Publication Boundary:**
  - `render_candidate_b_answer` renders single-line per-block extractive Turkish answers with `[S1]`..`[Sk]` citation markers, optional `"Evet."` / `"Hayır."` prefix for verified yes/no polarity, and explicit synthetic/undated caveats.
  - `verify_rendered_answer_grounding` re-verifies that every published factual statement traces to a verified citation span and contains zero adversarial instructions (`ADVERSARIAL_INSTRUCTION_IN_RENDERED_ANSWER`).

---

## 4. Deterministic versus Hybrid Decision Paths

```mermaid
flowchart LR
    Pack["Packed Neutral Evidence Slots (S1..Sk)"]
    Mode{"Execution Mode?"}
    Det["DETERMINISTIC_EXTRACTIVE (candidate-b-deterministic-v1)"]
    Hyb["LOCAL_PRETRAINED Hybrid (candidate-b-v1)"]
    DetPick["Per-Requirement Deterministic Selection (_deterministic_pick_for_req)"]
    Unamb{"Single Unambiguous Verified Candidate?"}
    LLM["Bounded Qwen3-1.7B-GGUF:Q8_0 Call (<=3 slots, JSON id only, libseccomp)"]
    Pol["Stage 6: Deterministic Grounded Polarity Pre-Check (0 LLM Polarity Overrides)"]
    Ver["Stage 7: Mandatory Independent Factual Verification"]
    Pub["Publish Extractive Answer + Validated Citations"]
    Fail["Fail-Closed Abstention (0 Citations)"]

    Pack --> Mode
    Mode -- "Preferred Research Profile (0 LLM calls)" --> Det --> DetPick --> Pol
    Mode -- "Experimental Hybrid Profile" --> Hyb --> Unamb
    Unamb -- "Yes (clear margin & grounding)" --> Pol
    Unamb -- "No (multiple viable verified candidates)" --> LLM --> Pol
    Pol -- "Grounded or Not Yes/No" --> Ver
    Pol -- "UNCERTAIN" --> Fail
    Ver -- "All Requirements Supported" --> Pub
    Ver -- "Any Check Fails" --> Fail
```

- **Key Operational Difference:** `DETERMINISTIC_EXTRACTIVE` uses real pinned Turkish BERT embeddings and native FAISS for retrieval, then performs all evidence selection, polarity resolution, conflict screening, and extractive rendering deterministically with **zero generation-model calls** (`model_ready=False`, `generation_model=None`). It is **not** completely model-free because pretrained BERT inference remains active for dense retrieval.
- **Hybrid Role Restriction:** In `LOCAL_PRETRAINED` hybrid mode, `Qwen3-1.7B-GGUF:Q8_0` never writes free-form legal prose and never overrides `UNCERTAIN` yes/no polarity; it may only propose a neutral slot ID (`{"status":"answer","id":"S1"}`) among already factually viable candidates, subject to full Stage 7 re-verification.

---

## 5. Shared Service Lifecycle, CLI/UI Integration, and Abstention Taxonomy

### 5.1 Shared `AnswerService` Lifecycle (`grounded/service.py`)

Both CLI (`python -m rag_chatbot answer`) and local Gradio UI (`python -m rag_chatbot serve`) execute through the same `AnswerService` context manager:

- States: `NOT_INITIALIZED` -> `LOADING` -> `READY` (or `DISABLED`, `MODEL_UNAVAILABLE`, `INDEX_UNAVAILABLE`, `DEGRADED`) -> `STOPPING` -> `STOPPED`.
- Mode guardrails enforced fail-closed (`ValueError`):
  - `DETERMINISTIC_EXTRACTIVE` requires a Candidate B config (`candidate-b-deterministic-v1` or `candidate-b-v1`) and forbids `--generation-descriptor` or `--deny-worker-network`.
  - `candidate-b-deterministic-v1` cannot run in `LOCAL_PRETRAINED` mode.
- **Documented CLI Operational Note:** `ui/server.py` (`serve --mode DETERMINISTIC_EXTRACTIVE`) automatically selects `backend="faiss"` and `embedding_descriptor="part-06.7-bert.json"`. On the CLI (`answer --mode DETERMINISTIC_EXTRACTIVE`), `prepare_engine` falls back to `HashProvider` (`python-test-double`) if `--backend` and `--embedding-descriptor` are omitted; therefore research CLI invocations must explicitly pass `--backend faiss --embedding-descriptor part-06.7-bert.json`.

### 5.2 Abstention and Error Status Taxonomy

| Status Code | Turkish UI Label | Meaning | Citations Emitted |
|---|---|---|---|
| `ANSWERED` | Doğrulanmış yanıt | All requirements independently supported and grounded | `>= 1` validated |
| `INSUFFICIENT_EVIDENCE` | Yeterli kaynak bulunamadı | Missing positive support, unresolved polarity, or unsupported claim | `0` |
| `CONFLICTING_EVIDENCE` | Çelişkili kaynaklar | Active provisions disagree on values, authorities, modalities, or polarity | `0` |
| `INELIGIBLE_SOURCE` | Uygun kaynak bulunamadı | Only superseded, future-dated, or non-eligible sources match | `0` |
| `UNCERTAIN_EFFECTIVE_STATUS` | Yürürlük durumu doğrulanamadı | Matching fixtures lack verified effective dates and `--allow-undated-fixtures` is off | `0` |
| `AMBIGUOUS_QUESTION` | Soru netleştirilmeli | Question is unbounded, malformed, or triggers adversarial question screening | `0` |
| `INVALID_INPUT` | Soru geçersiz | Empty, control-character, or overlong question (`> 600` chars) | `0` |
| `CONTEXT_BUDGET` | Soru kapsamı çok geniş | Prompt exceeds bounded token ceiling | `0` |
| `MODEL_UNAVAILABLE` / `INVALID_MODEL_OUTPUT` / `TIMEOUT` / `INTERNAL_ERROR` / `DISABLED` | Runtime/service state labels | Explicit technical failure or disabled mode; never fabricates answers | `0` |

---

## 6. Security and Trust Boundaries

```mermaid
flowchart TB
    subgraph LocalHost["Local Workstation / Loopback Boundary (127.0.0.1 Only)"]
        subgraph MainProc["Main Python Process (AnswerService + Gradio ASGI)"]
            Guards["ASGI Route Allowlist, Host/Origin Check, Body Size/Time Limits"]
            Corpus["Approved Synthetic Corpus Only (No Uploads, No Remote URLs)"]
            Enc["Local Pinned BERT + Native FAISS (HF_HUB_OFFLINE=1)"]
            Verify["Untrusted-Data Injection Filter + Independent Span/Factual Verifier"]
            Render["HTML-Escaped Source Cards + Synthetic/Effective-Status Caveats"]
        end
        subgraph WorkerProc["Optional Spawned ModelWorker (LOCAL_PRETRAINED Only)"]
            Seccomp["Linux libseccomp Network Denial (socket/connect EPERM)"]
            GGUF["SHA-256 Verified GGUF + Pinned llama.cpp b13019 (OS Pipe IPC)"]
        end
    end
    ExtNet["External Network / Public Tunnel (DENIED)"]

    Guards --> Verify
    Corpus --> Enc --> Verify --> Render
    Verify -. "Bounded JSON over OS Pipe" .-> Seccomp --> GGUF
    Seccomp -. "Blocked (EPERM)" .-x ExtNet
    Guards -. "Public share=False, Telemetry Off" .-x ExtNet
```

See [docs/security-and-trust-boundaries.md](security-and-trust-boundaries.md) for full threat boundaries and unresolved OS-level release blockers (`P09-21`, `P09-27`).

---

## 7. Known Architectural Limitations

1. **Zero-Lexical-Overlap Turkish Paraphrases (`A2`):** When a question replaces concrete regulatory nouns with everyday synonyms having zero stem overlap with the provision body, the deterministic lexical body-grounding guard conservatively abstains even when BERT dense retrieval ranks the right article `#1` (observed `1/15` strict on frozen pre-patch PART 10.1d `A2` despite `15/15` `R@10`).
2. **No Generative Synthesis:** By design, Candidate B renders extractive verified provisions with scope/qualifier context rather than free-form paraphrased legal prose.
3. **Rule-Based Prompt-Injection Ceiling:** Structural NFKC/diacritic-folded screening cures the known bypass mechanisms (`F-01`) but cannot guarantee universal immunity against arbitrary unseen adversarial paraphrases.
4. **CPU Latency of Local GGUF Models:** On a 2-vCPU remote VM, single `Qwen3-1.7B-GGUF:Q8_0` calls require `~21–34 s`, which exceeds an `8.0 s` interactive `p95` budget whenever hybrid disambiguation fires.
5. **Synthetic Corpus Scope & Unresolved Release Blockers:** Only approved synthetic fixtures are indexed; real regulation corpora, OS filesystem confinement (`P09-21`), historical credential revocation (`P09-27`), and blinded human evaluation (`D10D-28`) remain outside the prototype scope.
