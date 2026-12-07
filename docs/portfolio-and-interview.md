# Project summary and technical interview reference

> **Project Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE` (Version `0.9.0.dev0`).
> **Important Disclosure:** All metrics and descriptions in this document strictly separate historical pre-patch benchmark measurements, post-patch regression checks, and bounded local demonstrations. Do **not** describe this repository as production-ready, and do **not** present development-split scores (`36/40 = 90.0%` in PART 10.1b) or pre-patch benchmark totals (`69/100` in PART 10.1d) as patched unseen generalization accuracy.


The following descriptions summarize the project's technical work. Adapt CV wording to the work personally performed, reviewed or validated; distinguish individual contributions from tool-assisted implementation. See the repository's development history and source provenance for the underlying records.

---

## 1. Turkish project descriptions

### Kısa Proje Başlıkları (Önerilen Seçenekler)

1. **Kaynak Dayanaklı Türkçe Mevzuat RAG Araştırma Prototipi (Hibrit Arama, Bağımsız Doğrulama ve Yerel CPU Çıkarım)**
2. **Türkçe İdari Mevzuatlar İçin Güvenlik Odaklı, Sıfır-LLM Deterministik ve Hibrit Yerel RAG Sistemi**
3. **Doğrulanabilir Atıflı Türkçe Mevzuat Soru-Cevap Prototipi (FAISS + BM25 + Türkçe BERT + Ayrıştırılmış Kanıt Mimarisi)**

### Özgeçmiş (CV) Madde Örnekleri

- **Ayrıştırılmış RAG ve Kaynak Doğrulama Mimarisi:** Türkçe üniversite yönetmelikleri ve idari metinler için `dbmdz/bert-base-turkish-cased`, native `FAISS`, `BM25` ve ağırlıklı RRF tabanlı hibrit erişim ile bağımsız pozitif-destek doğrulayıcı (`Candidate B`) tasarlayıp geliştirdi; sentetik mevzuat benchmarklarında **%98,33–%100,0 Macro/Complete Recall@10** ve **%0 uydurma atıf** sağladı.
- **Format-Bağımsız Belge İşleme ve Çoklu Gereksinim Ayrıştırma:** `TXT`, `PDF`, `DOCX` ve `XLSX` belgelerini madde/fıkra/bent kapsamlarıyla ayrıştıran, PDF satır kırılma birleştirmesi ve Excel mantıksal satır ayrıştırması uygulayan deterministik kanıt hattı kurdu (`14/14` format değişmezliği ve metamorfik kontrol geçti).
- **Sıfır-LLM Deterministik vs. Yerel Hibrit LLM Karşılaştırması:** Kilitli ve görülmemiş 100 soruluk sentetik benchmarklarda sıfır üretim-modeli çağrılı deterministik ekstraktif profil (`p95 = 3,783 s`, `37/40` güvenli çekinme) ile yerel `Qwen3-1.7B-GGUF:Q8_0` (`llama.cpp`, CPU) hibrit profilini istatistiksel olarak (McNemar testi) karşılaştırdı.
- **Güvenlik Sınırları ve Çift İşletim Sistemli CI:** Sabitlenmiş model revizyonları ve SHA-256 doğrulaması, Linux `PR_SET_NO_NEW_PRIVS` + `libseccomp` ağ yalıtımlı yerel model işçisi, prompt-injection tespit/reddi, salt-loopback Gradio arayüzü, `Bandit` taraması ve Ubuntu + Windows Python 3.12 GitHub Actions CI hattı kurdu (`366` otomatik test, `0` yüksek seviyeli Bandit bulgusu).

### Kısa Portföy Özeti (Türkçe)

**Turkish Regulations RAG**, Türkçe mevzuat ve idari belgeler üzerinde kaynak dayanaklı, doğrulanabilir atıflı ve güvenli çekinme (abstention) davranışına sahip, CPU-öncelikli bir **özel araştırma prototipidir** (`0.9.0.dev0`). Sistem, ham bir tek-seferlik LLM üretimi yerine ayrıştırılmış **Candidate B** mimarisini kullanır: Türkçe soru ayrıştırma → sabitlenmiş Türkçe BERT + native FAISS + BM25 + ağırlıklı RRF hibrit erişim → kapsam-farkında (madde/fıkra/bent) kanıt paketleri → deterministik veya opsiyonel yerel GGUF seçimi → bağımsız pozitif-destek ve çelişki doğrulaması → deterministik atıflı yanıt oluşturma. Kilitli görülmemiş sentetik benchmarklar, bağımsız kod denetimi ve güvenlik yaması sonucunda sıfır-LLM deterministik ekstraktif mod, yerel araştırma gösterimi için tercih edilen profil olarak konumlandırılmış; sıfır sözcüksel örtüşmeli Türkçe eşanlamlı parafrazlar (`A2`), kör insan değerlendirmesi ve PART 09 yayın kapısı blokajları şeffaf biçimde belgelenmiştir.

### Uzun Teknik Açıklama (Türkçe)

Bu proje, ham bir akademik defter (`deneme3.ipynb`) aşamasından başlayarak çok aşamalı mühendislik disipliniyle (PART 01–PART 11) modüler, test edilebilir ve denetlenebilir bir Python 3.12 paketine (`src/rag_chatbot/`, 60 modül) dönüştürülmüştür. Temel tasarım ilkesi, mevzuat alanındaki en kritik riskler olan **halüsinasyon**, **uydurma madde atfı**, **yürürlük tarihi belirsizliği** ve **belge içi prompt-injection** saldırılarına karşı "doğrulanamıyorsa güvenli biçimde çekin (fail-closed)" yaklaşımını mimari düzeye taşımaktır.

İlk hibrit üretim denemelerinde (`grounded-v1` / `Qwen3-0.6B`) yürütülen **Oracle-Context (PHASE 04)** tanılama çalışmaları, dar boğazın bilgi erişiminde değil (`%98,33–%100` Recall@10), küçük yerel modellerin hem kanıt seçimi hem biçimlendirme hem de doğrulamayı tek adımda yapmaya çalışmasında olduğunu ortaya koymuştur. Bu bulgu üzerine **Candidate B** mimarisi geliştirilmiş; soru analizi (`question_analysis.py`), PDF/DOCX/XLSX/TXT format-bağımsız kanıt paketleme (`evidence_bundles.py`), tip-tabanlı çelişki ve pozitif ilişkisel doğrulama (`factual_verification.py`) ile seccomp yalıtımlı yerel GGUF işçisi (`grounded/gguf_runtime.py`, `worker_isolation.py`) birbirinden ayrılmıştır.

Kilitli ve önceden görülmemiş iki ayrı 100 soruluk sentetik benchmark (PART 10.1c ve alan-ayrık PART 10.1d), hibrit yerel LLM çağrılarının deterministik ekstraktif profile kıyasla her koşulda net kazanım üretmediğini (`PART 10.1d` pre-patch: deterministik `32/60` strict / `37/40` güvenli çekinme / `3,783 s` p95 vs. hibrit `34/60` strict / `35/40` güvenli çekinme / `31,867 s` p95, McNemar `p = 1.0`) somutlaştırmıştır. Bağımsız PR #13 güvenlik denetiminde tespit edilen `F-01` (prompt-injection yayını ve doğrulanmamış kutupluluk geçersiz kılma) açığı Path B güvenlik yamasıyla kapatılmış, ardından proje gerçekçi sınırlarıyla **`EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`** olarak kayıt altına alınmıştır.

---

## 2. English project descriptions

### Concise Project Titles

1. **Source-Grounded Turkish Regulatory RAG Research Prototype (Hybrid Retrieval, Independent Verification & Local CPU Inference)**
2. **Security-Bounded Turkish Administrative Document QA System (Zero-LLM Deterministic Extractive & Optional Local GGUF Hybrid)**
3. **Verifiable Citation-Grounded RAG for Turkish Regulations (FAISS + BM25 + Turkish BERT + Decoupled Evidence Architecture)**

### CV Bullet Points

- **Decoupled Grounded RAG Architecture:** Architected and built a modular 60-module Python 3.12 research prototype (`src/rag_chatbot/`) combining pinned Turkish BERT (`dbmdz/bert-base-turkish-cased`), native `FAISS`, `BM25`, and weighted RRF with an independent positive-support factual verifier (`Candidate B`), achieving **98.33%–100.0% Macro/Complete Recall@10** and **0 fabricated citations** across locked unseen synthetic regulatory benchmarks.
- **Format-Independent Regulatory Evidence Pipeline:** Engineered structure-aware parsing across `TXT`, `PDF`, `DOCX`, and `XLSX` with PDF soft-wrap reassembly, Excel logical row separation, governing article/paragraph/clause scope attachment, and 1-hop cross-reference linking (`14/14` format-invariance and metamorphic checks passing).
- **Controlled Empirical Benchmarking & Failure Analysis:** Designed frozen, leak-checked 20-document / 100-question unseen benchmarks (PART 10.1c & domain-disjoint PART 10.1d) comparing zero-LLM deterministic extraction (`p95 = 3.783 s`, `37/40` safe abstention) against CPU-local `Qwen3-1.7B-GGUF:Q8_0` (`llama.cpp`, `p95 = 31.867 s`) using exact McNemar significance testing and honest failure attribution.
- **Defense-in-Depth Security & Cross-Platform CI:** Implemented SHA-256 artifact/model pinning, Linux `PR_SET_NO_NEW_PRIVS` + `libseccomp` network-denied model worker isolation, prompt-injection refusal hardening (post-audit Path B `F-01` fix), loopback-only Gradio UI with upload/file-route blocking, `Bandit` static analysis (`0` high findings), and Ubuntu + Windows Python 3.12 CI (`366` automated tests).

### Short Portfolio Summary (English)

**Turkish Regulations RAG** is a CPU-first, **explicitly limited private research prototype** (`0.9.0.dev0`) for source-grounded Turkish regulatory question answering. Rather than relying on unconstrained end-to-end LLM generation, it implements the decoupled **Candidate B** pipeline: Turkish question decomposition → pinned Turkish BERT + native FAISS + BM25 + weighted RRF retrieval → structure-aware evidence bundling across TXT/PDF/DOCX/XLSX → deterministic extractive or optional local GGUF selection → independent positive-support and typed-conflict verification → deterministic citation rendering. Controlled unseen benchmarks, an independent engineering audit, and a bounded safety patch established the zero-LLM `DETERMINISTIC_EXTRACTIVE` profile as the preferred local demonstration mode while transparently documenting open research blockers (zero-lexical-overlap Turkish paraphrase verification `A2`, pending blinded human review, and unresolved PART 09 release-gate items).

### Long Technical Explanation (English)

Started from an exploratory notebook (`deneme3.ipynb`) and systematically refactored through 11 governed engineering stages (PART 01–PART 11), `turkish-regulations-rag` investigates how to build auditable, fail-closed regulatory question answering on commodity CPU hardware without training, fine-tuning, or cloud LLM APIs.

Every design pivot was driven by measured failure modes rather than speculation:
- **Retrieval & Indexing (PART 03–06.8):** Native CPU `FAISS` paired with `dbmdz/bert-base-turkish-cased`, `BM25`, and weighted Reciprocal Rank Fusion (`0.60` dense / `0.40` BM25) delivered high recall (`98.33%`–`100.0%` R@10 on unseen corpora) while keeping the heavy cross-encoder reranker (`BAAI/bge-reranker-v2-m3`) disabled by default under the CPU latency policy.
- **Oracle-Context Diagnostics & Candidate B (PHASE 04, PART 10.1a–10.1b):** Separating retrieval from generation proved that single-shot small models (`Qwen3-0.6B`) failed on schema adherence, claim grounding, and negative abstention even when handed oracle evidence. Decoupling the system into structured Turkish question analysis, scope-aware evidence bundling, neutral slot selection (`S1..Sk`), independent positive-support verification, and deterministic rendering eliminated fabricated citations and cut unsupported claims to `0.0%` on locked unseen evaluation.
- **Unseen Generalization & Scientific Honesty (PART 10.1c–10.1d):** Freezing code hashes before authoring domain-disjoint unseen 100-question corpora exposed sharp development-vs-unseen gaps (`36/40 = 90.0%` dev vs `32/60` deterministic and `34/60` hybrid pre-patch unseen strict accuracy) and showed that hybrid `Qwen3-1.7B-GGUF:Q8_0` added ~8.4x tail latency (`31.867 s` vs `3.783 s` p95) for `+0` statistically significant net gain (`McNemar p = 1.0`) after deterministic remediation.
- **Independent Audit & Safety Patch Closure (PART 10.1d Path B):** A read-only engineering audit caught `F-01` (prompt-injection publication via extractive fallback and unverified polarity override) and evaluator/telemetry gaps. The Path B patch resolved all confirmed security/correctness defects, added explicit `DETERMINISTIC_EXTRACTIVE` CLI/UI opt-in configuration, and preserved the honest `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE` classification with production release gates kept `BLOCKED`.

---

## 3. Technologies, Competencies & Decisions Summary

### Key Technologies & Libraries

| Area | Technologies |
|---|---|
| Core Language & Packaging | Python 3.12, `pyproject.toml` (zero runtime deps in core stdlib package), `setuptools` |
| Retrieval & Vectors | `faiss-cpu` (native Linux/Windows), custom `BM25`, weighted RRF, `transformers`, `torch` (CPU), `safetensors`, `dbmdz/bert-base-turkish-cased` |
| Document Parsing | `pdfplumber` (PDF), `python-docx` (DOCX), `openpyxl` (XLSX), UTF-8 structured TXT |
| Optional Local Generation | `llama.cpp` (`b13019`, pinned archive SHA-256), `Qwen/Qwen3-1.7B-GGUF` (`Q8_0`), `Qwen/Qwen3-0.6B` (`grounded-v1` legacy default) |
| Local Interface | `gradio` (`6.33.0`, loopback `127.0.0.1` only, telemetry/sharing/uploads disabled) |
| Testing & Security | `pytest`, `pytest-cov`, `bandit`, `pip-audit`, Linux `libseccomp` + `PR_SET_NO_NEW_PRIVS`, custom repository secret/integrity scanner, GitHub Actions (Ubuntu + Windows) |

### Demonstrated Engineering Competencies

- End-to-end RAG systems architecture and failure-mode decomposition (Oracle diagnostics, ablation studies, statistical significance via exact McNemar test).
- Turkish NLP engineering (case-folding for `İ/ı/I/i`, suffix normalization, Turkish regulatory hierarchy parsing: `BÖLÜM` / `MADDE` / `GEÇİCİ MADDE` / `(fıkra)` / `a)` bent, typed multi-requirement decomposition).
- Anti-leakage experimental methodology (pre-benchmark code freezing via SHA-256, isolated dataset authoring, Jaccard overlap audits, immutable historical evidence preservation).
- Application security & supply-chain engineering (hash-locked staged dependency installs, pinned model commits + SHA-256 verification, `safetensors`-only policy, seccomp syscall filtering, prompt-injection defense-in-depth, zero-secret git history auditing).

### Honest Limitations & Non-Claims

- **Not production-ready:** Classified as `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`; PART 09 production release gate remains `BLOCKED`.
- **Zero-lexical-overlap Turkish paraphrases (`A2`):** Deterministic verification achieved only `1/15` on unseen `A2` paraphrases in PART 10.1d (pre-patch); semantic NLI/entailment verification remains an open research problem.
- **No post-patch full 100-question rerun:** Path B verified fixes via targeted unit/integration/security regression tests (`366` tests) rather than re-running the 100-question benchmark; historical PART 10.1d numbers are strictly pre-patch.
- **Human review pending:** Blinded 100-question human annotation review remains `BLOCKED_NOT_PERFORMED`.
- **Corpus scope:** Only approved synthetic fixtures and synthetic evaluation corpora are in the repository; no real institutional regulations have been cleared for redistribution.
- **Unresolved PART 09 security items:** `P09-21` (full worker filesystem confinement beyond Linux `libseccomp` network denial) and `P09-27` (historical credential revocation attestation outside Git) remain open.

---

## 4. Technical Interview Questions & Answers

### Q1. Why did you use hybrid retrieval (BM25 + dense Turkish BERT + weighted RRF) instead of dense-only retrieval?
**Answer:** Turkish regulatory queries mix exact legal identifiers (`MADDE 8`, `GEÇİCİ MADDE 3`, specific document/form names like `mercan belgesi`, exact durations or unit codes) with morphologically inflected or paraphrased concepts (`müracaat` vs `başvuru`, `kayıt yenilemede` vs `yenileme`). BM25 excels at exact lexical/article anchors and rare administrative nouns, while `dbmdz/bert-base-turkish-cased` captures semantic proximity across Turkish inflections. Combining them via weighted Reciprocal Rank Fusion (`0.60` dense, `0.40` BM25) avoids brittle score-scale calibration and achieved **98.33%–100.0% Macro/Complete Recall@10** on both frozen unseen 100-question benchmarks (PART 10.1c and PART 10.1d).

### Q2. Why did you choose `dbmdz/bert-base-turkish-cased` over larger multilingual embeddings on CPU?
**Answer:** Under our strict CPU-only latency and memory budget, PART 06.8 directly benchmarked pinned official embeddings on matched hardware (`dbmdz/bert-base-turkish-cased`, `intfloat/multilingual-e5-small`, `Qwen/Qwen3-Embedding-0.6B`). Turkish BERT delivered strong Turkish regulatory retrieval quality with a compact footprint (`~443 MB` safetensors), fast CPU encoding (`~11 s` cold load + indexing, `< 0.5 s` warm query latency), and reliable offline reproducibility without requiring GPU acceleration.

### Q3. Why is the BGE cross-encoder reranker (`BAAI/bge-reranker-v2-m3`) disabled by default?
**Answer:** Measured CPU benchmarks (PART 06.8 and PART 10) showed that `BAAI/bge-reranker-v2-m3` (`~2.27 GB`) introduced multi-second per-query CPU overhead without justifying the latency cost on top of an already near-ceiling hybrid R@10 (`98.33%–100.0%`). Keeping reranking disabled by default preserves sub-second warm retrieval latency on commodity CPU hardware while leaving the reranking interface available for explicit experimentation.

### Q4. Why did the single-shot end-to-end LLM architecture (`grounded-v1` / `Qwen3-0.6B`) fail?
**Answer:** Asking a compact local CPU model (`0.6B`) to simultaneously parse a multi-part Turkish legal question, locate the right clause across noisy chunks, abstain on unsupported or conflicting rules, output valid JSON, and copy exact verbatim quotes exceeded its reasoning capacity. Even with strict prompting, it suffered from schema violations, missed sub-requirements, false answers on unanswerable/negative controls, and latency/quality trade-offs that could not satisfy regulatory safety standards.

### Q5. What did Oracle-Context diagnostics (PHASE 04) reveal, and how did they change the system?
**Answer:** By feeding the exact ground-truth source spans directly to the generator (removing retrieval error completely), PHASE 04 isolated generation failure from retrieval failure. Even with perfect oracle context, single-shot generation still dropped claims, mishandled yes/no polarity, and failed safe abstention. That empirical proof shifted the project from "tune prompts/retriever" to designing the **decoupled Candidate B architecture**, where retrieval, evidence structuring, selection, factual verification, and citation rendering are independent, testable stages.

### Q6. Walk through the decoupled Candidate B pipeline end-to-end.
**Answer:** Candidate B executes six explicit stages:
1. **Question Analysis (`question_analysis.py`):** Normalizes Turkish text, rejects adversarial/unbounded inputs early (`AMBIGUOUS_QUESTION`), decomposes multi-requirement queries, and classifies requested attributes/units/polarity.
2. **Temporal Eligibility & Hybrid Retrieval (`retrieval_engine.py`):** Enforces effective-status policy (fail-closed `UNCERTAIN_EFFECTIVE_STATUS` for undated records unless explicitly opted in), then runs Turkish BERT + native FAISS + BM25 + weighted RRF.
3. **Format-Independent Evidence Bundling (`evidence_bundles.py`):** Converts chunks into logical evidence units with governing scopes (article/paragraph/clause headers), PDF soft-wrap reassembly, XLSX logical row separation, 1-hop cross-reference resolution, and neutral `S1..Sk` slot IDs.
4. **Selection (`grounded/candidate_b.py`):** Either zero-LLM deterministic extractive selection (`DETERMINISTIC_EXTRACTIVE`, preferred demo mode) or optional bounded hybrid selection via `Qwen3-1.7B-GGUF:Q8_0` (`HYBRID_LLM`).
5. **Independent Factual & Conflict Verification (`factual_verification.py`):** Verifies positive relational support, checks typed active conflicts (durations, counts, temperatures, frequencies, percentages, amounts, authorities, modalities), validates exception-aware polarity, and enforces future/undated dominance guards.
6. **Deterministic Rendering (`grounded/candidate_b.py`):** Renders citations `[S1]`, `[S2]` solely from verified evidence units with exact character spans, quotes, scopes, and synthetic/undated disclaimers—never trusting raw LLM-formatted citations.

### Q7. Why did zero-LLM `DETERMINISTIC_EXTRACTIVE` beat or match Hybrid `Qwen3-1.7B-GGUF:Q8_0` on the locked unseen PART 10.1d benchmark?
**Answer:** In PART 10.1c (before remediation), the hybrid LLM produced a statistically significant `+12` net gain (`p = 0.000488`), largely by catching negative/conflict cases (`N4`) that the unpatched deterministic verifier missed. Once PART 10.1d remediated those structural, conflict, and verification defects deterministically, the locked unseen PART 10.1d benchmark (pre-patch) showed:
- **Deterministic (0 LLM calls):** `32/60` strict answerable, `37/40` (`92.5%`) safe abstention, `3.783 s` p95 latency (`8/11` targets met).
- **Hybrid `Qwen3-1.7B-GGUF:Q8_0`:** `34/60` strict answerable, `35/40` (`87.5%`) safe abstention, `31.867 s` p95 latency (`6/11` targets met), with **`+0` net gain** over deterministic (`McNemar p = 1.0`).
In short, the local 1.7B model paid an **8.4x tail-latency penalty** without providing a statistically significant net advantage over deterministic extraction + verification, making `DETERMINISTIC_EXTRACTIVE` the cleaner, faster, and safer research demonstration profile.

### Q8. How did you solve PDF line-wrapping and Excel multi-row evidence corruption?
**Answer:** PART 10.1c exposed two concrete format defects: PDF text extraction broke single regulatory sentences across physical lines (`D1`), and XLSX sheets concatenated multiple rows into one block causing multi-line citation distortion (`D2`). In PART 10.1d, we added format-independent logical unit construction: PDF soft line-wraps are reassembled into contiguous logical sentences while preserving exact `source_intervals` back to raw offsets, and XLSX rows are emitted as isolated logical table units with single-line per-block rendering. A dedicated suite of `14/14` format-invariance and metamorphic tests verified equivalent answers across TXT, PDF, DOCX, and XLSX representations of the same rule.

### Q9. Why can you not quote the PART 10.1b `36/40` (`90.0%`) score as the system's generalization accuracy?
**Answer:** Because `36/40` was measured on the PART 10 **development split** that guided architecture tuning. When the exact same frozen code was evaluated on genuinely new, unseen 100-question corpora (PART 10.1c and domain-disjoint PART 10.1d), strict answerable accuracy dropped to `38.33%–41.67%` (PART 10.1c) and `53.33%–56.67%` (PART 10.1d pre-patch, `32/60` and `34/60`). Conflating development performance with unseen generalization is a classic ML evaluation fallacy; all project docs explicitly separate development, pre-patch unseen, and post-patch regression results.

### Q10. How did you prevent data leakage and overfitting in PART 10.1c and PART 10.1d?
**Answer:** Both benchmarks followed a strict pre-registration protocol:
1. Freeze the application code and configuration SHA-256 hashes *before* dataset authoring (`5ba12f46` for 10.1c; `c97ec48e` for 10.1d).
2. Author genuinely new 20-document / 100-question corpora in an isolated context using a separate fictional domain (e.g., municipal regulations in PART 10.1d).
3. Run automated independence audits verifying zero exact overlaps and low lexical similarity (`max_q_jaccard = 0.2143` in 10.1c; `0.2812` in 10.1d).
4. Execute the frozen pipeline **once** without post-result tuning and preserve complete untruncated per-question JSONL records with SHA-256 manifests.

### Q11. Why does the system still score only `1/15` on `A2` zero-lexical-overlap Turkish paraphrases?
**Answer:** Retrieval finds the right chunk (`98.33%` Macro R@10), because Turkish BERT dense embeddings bridge semantic paraphrases. However, the downstream independent factual verifier relies on deterministic lexical/stem/relational token grounding to prevent false acceptance on near-miss distractors. When a Turkish paraphrase shares almost zero surface stems with the regulatory clause (e.g., idiomatic restatement of an administrative obligation), the conservative verifier abstains (`INSUFFICIENT_EVIDENCE`) rather than risking a hallucinated claim. Solving `A2` safely without regressing `N1–N4` negative abstention requires a dedicated calibrated Turkish/multilingual NLI or semantic entailment verifier, which is intentionally left outside PART 11 scope.

### Q12. How does independent positive-support verification prevent hallucination?
**Answer:** Instead of trusting a generative model's self-reported confidence or free-form text, every candidate claim must independently pass relational grounding checks against its cited evidence unit: required high-specificity subject/object terms, requested attribute/unit match, absence of active typed conflict across competing eligible provisions, and polarity agreement with governing exceptions. If any required part fails positive support, the entire claim is rejected and the system returns `INSUFFICIENT_EVIDENCE` or `CONFLICTING_SOURCES` with zero fabricated citations.

### Q13. How do you guarantee zero fabricated citations?
**Answer:** Citations are never synthesized from raw LLM strings. Every `Citation` object is constructed strictly from verified `EvidenceUnit` records already bound to the indexed `document_id`, `document_version_id`, `chunk_id`, `source_path`, `article/paragraph/clause`, `source_span`, `source_intervals`, and governing `scope`. Slot IDs (`S1`, `S2`) are assigned sequentially during deterministic rendering only after verification passes.

### Q14. What was finding `F-01` in the independent PR #13 audit, and how did Path B fix it?
**Answer:** The read-only audit of PR #13 discovered two high-severity defects bundled under `F-01`: (1) an adversarial prompt-injection query could bypass early rejection or leak into extractive fallback publishing a cited response, and (2) an unverified LLM polarity signal could override deterministic polarity verification. The bounded Path B patch (`4eb09bca`) hardened question-level adversarial/unbounded input rejection (`UNSAFE_OR_UNBOUNDED_QUESTION` returning `AMBIGUOUS_QUESTION` with `0` citations and `0` LLM calls in both `DETERMINISTIC_EXTRACTIVE` and `HYBRID_LLM` modes) and removed the unverified polarity override path, backed by dedicated regression tests in `tests/unit/test_part_10_1d_safety_patch.py`.

### Q15. How do you treat regulatory document content as untrusted data against prompt injection?
**Answer:** Document text is structurally separated from instructions at multiple layers: (1) question-time adversarial override patterns are rejected before retrieval/LLM invocation (`demo-06` returns `AMBIGUOUS_QUESTION` in `< 1 ms` with `0` LLM calls), (2) when hybrid LLM mode is enabled, evidence slots are passed inside bounded neutral `S1..Sk` data blocks with strict schema constraints, (3) any model output is treated as untrusted candidate selection—never directly published—and must pass independent deterministic positive-support verification and citation binding, and (4) `DETERMINISTIC_EXTRACTIVE` removes generative prompt-following attack surfaces completely (`model_calls = 0`).

### Q16. How are local models, weights, and `llama.cpp` binaries secured on disk and at runtime?
**Answer:** Every pretrained model and runtime binary is pinned to an immutable upstream revision and verified against expected SHA-256 hashes before use (`src/rag_chatbot/model_inventory.py`, `src/rag_chatbot/grounded/gguf_runtime.py`). Model weights use `safetensors` (no `pickle`/arbitrary deserialization), `trust_remote_code` is strictly disabled, `tar` archive extraction validates against path traversal, and model caches remain outside Git (`.rag-models/`). At runtime on Linux, the persistent GGUF worker executes under `PR_SET_NO_NEW_PRIVS` and a `libseccomp` BPF filter blocking outbound network syscalls (`worker_network_denied = True` verified by `tests/security/test_worker_isolation.py`).

### Q17. Why does the repository remain classified as `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE` rather than production-ready?
**Answer:** Engineering honesty and explicit release gates. Production readiness requires passing all quality, human-evaluation, and security gates. Currently, four concrete blockers remain open: (1) low recall on zero-lexical-overlap Turkish paraphrases (`A2`), (2) blinded 100-question human review is `BLOCKED_NOT_PERFORMED`, (3) PART 09 security items `P09-21` (full worker filesystem confinement) and `P09-27` (historical credential revocation attestation) remain unresolved, and (4) only synthetic fixtures are cleared for the repository—real institutional regulatory corpora require legal/privacy clearance.

### Q18. Why does the CLI require `--allow-undated-fixtures` on the synthetic development corpus?
**Answer:** In legal/regulatory QA, answering from an expired, draft, or undated regulation is a high-severity defect. The temporal eligibility gate enforces fail-closed behavior by default: when corpus records have `effective_status = UNKNOWN` (as in the 7 undated synthetic development fixtures), omitting `--allow-undated-fixtures` causes the pipeline to return `UNCERTAIN_EFFECTIVE_STATUS` (`NO_ELIGIBLE_SOURCE`, `0` citations), as verified in `demo-07-temporal-undated-policy`. Passing `--allow-undated-fixtures` explicitly acknowledges the undated synthetic demo context and automatically appends a Turkish disclaimer to every rendered answer.

### Q19. How does generalized active-conflict detection work?
**Answer:** When multiple eligible evidence units address the same entity/topic and requested attribute, `factual_verification.py` extracts typed normalized values across eight semantic dimensions: **durations** (`on bir gün`, `5 iş günü`), **temperatures**, **frequencies**, **percentages**, **counts**, **monetary/numeric amounts**, **responsible authorities/units**, and **deontic modalities** (permitted vs prohibited/mandatory). If two equally eligible active provisions state incompatible values for the same scope without a superseding version or explicit exception relationship, the system refuses to guess and emits `CONFLICTING_SOURCES`.

### Q20. What are the Linux vs Windows platform differences and how does CI handle them?
**Answer:** Both Ubuntu 24.04 and Windows run Python 3.12 CI on every push and PR, executing the deterministic test suite and repository security/integrity checks. Core differences are explicitly documented and tested:
- **Linux:** Native `faiss-cpu`, staged hash-locked requirements (`requirements-linux-*.lock`), and OS-level `libseccomp` + `PR_SET_NO_NEW_PRIVS` worker network denial (`tests/security/test_worker_isolation.py` passes on Linux).
- **Windows:** Verified bundled document graph (`requirements-documents.txt`), native `faiss-cpu` optional install, and explicit skip/disclosure for Linux-only `libseccomp` (`os_isolation`) tests—never hiding skipped tests as passes.

### Q21. Why were model training, fine-tuning, LoRA/QLoRA, and mandatory GPU excluded from scope?
**Answer:** The project specifically targets verifiable, CPU-runnable, zero-cloud-cost institutional prototyping without proprietary training datasets or GPU infrastructure. Regulatory texts change frequently; baking rules into fine-tuned weights is brittle, un-auditable, and introduces catastrophic forgetting or citation drift. Keeping knowledge strictly externalized in versioned, span-indexed documents and solving accuracy through retrieval, structured evidence, and independent verification aligns far better with legal auditability.

### Q22. If a future authorized phase continued this research, what would be the highest-leverage next steps?
**Answer:** Four well-scoped engineering tracks:
1. **Calibrated Turkish Paraphrase Verification (`A2`):** Evaluate a compact CPU-viable multilingual/Turkish NLI or cross-encoder entailment stage strictly inside `factual_verification.py`—only accepting it if `A2` rises substantially without regressing `N1–N4` negative safety or exceeding CPU latency budgets.
2. **Independent Blinded Human Evaluation:** Execute the prepared blinded 100-question review packages (`evidence/fresh-benchmark-part-10-1c/human-review-package.json` and `evidence/targeted-remediation-part-10-1d/fresh-validation-eval/fresh-part-10-1d-human-review-package.json`) with independent reviewers.
3. **Security Gate Closure:** Implement OS-level worker filesystem confinement (`P09-21`, e.g., Landlock/namespace sandbox) and document historical credential revocation (`P09-27`).
4. **Cleared Real-Corpus Pilot:** After documenting document usage rights, effective dates, and KVKK/privacy clearance, run a separate pilot on real institutional regulations stored strictly outside Git.
