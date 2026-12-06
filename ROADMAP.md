# RAG Chatbot roadmap

| Part | Stage | Scope | Status |
|---|---|---|---|
| 01 | 02.1 | Security Clearance & Working Copy Preparation | Complete |
| 02 | 03.1 | Notebook Recovery & Refactoring | Complete, verified offline on Windows |
| 03 | 03.2 | Baseline RAG Pipeline | Synthetic baseline and native Linux FAISS verified (B02 PASS) |
| 04 | 04.1 | Advanced Document Ingestion | Accepted; synthetic parsers verified in bundled Windows runtime |
| 05 | 04.2 | Chunking, Embedding & Vector Index | Synthetic lifecycle and native FAISS verified. Actual BERT and Qwen comparison passes I03 |
| 06 | 04.3 | Hybrid Retrieval & Reranking | Native hybrid retrieval and H01 verified. BGE stays disabled by default under the CPU latency policy |
| 06.5 | 04.3 remediation | Runtime Remediation & Retrieval Quality Stabilization | Complete; Linux/native FAISS and span-v1 verified, I03/H01 blocked |
| 06.6 | 04.3 refinement | Pretrained Validation & Retrieval Quality Refinement | Historical partial result. Span-v2 improved development; its fresh control failed and model work was blocked |
| 06.7 | 04.3 validation | Actual Model Validation & Evidence Generalization | Historical preservation. Span-v3 remediates known control; the original fresh R67-08 result remains FAIL |
| 06.8 | 04.3 remediation | Actual CPU validation and structured source evidence | Model measurements and evidence contract preserved. Evidence generalization target FAIL |
| 07 | 04.4 | LLM Integration & Grounded Generation | Local CPU prototype verified on synthetic data. Historical quality targets remain open |
| 08 | 04.5 | Gradio UI & Operational Security | Local synthetic research UI implemented. Acceptance and security scope recorded |
| 09 | 05.1 | Automated Testing & Security | Verified scoped Linux and model regression. See the PART 09 release gate |
| 10 | 05.2 | RAG Benchmark & Performance | Provisional synthetic benchmark measured. Independent human review pending |
| 10.1a | 05.2 remediation | Controlled Model Selection, Task Reformulation & Oracle Diagnostics | Diagnostics complete (CONDITIONAL); Qwen3-4B-GGUF:Q4_K_M selected as PART 10.1b development target under revised decoupled Candidate B |
| 10.1b | 05.2 remediation | Decoupled Candidate B Evidence Architecture & Hybrid Verification | Implemented opt-in & hardened (`candidate-b-v1`, mandatory seccomp GGUF worker, verified real `Qwen3-1.7B-Q8_0` across AnswerService/CLI/UI); hardened dev rerun 36/40 strict automated (human review pending), 46/46 individual claim support, 20/20 deliberate negative safe, `p50=12.56s`/`p95=15.72s` (`B10B-24` > 8s `NOT_MET`; `CONDITIONAL` for PART 10.1c; Draft PR #11; release gate BLOCKED) |
| 10.1c | 05.2 validation | Fresh 100-Question Locked Generalization Benchmark | Complete (Option D — Hold at PART 10.1; PART 11 `BLOCKED`; release gate `BLOCKED`): genuinely new 20-doc (TXT/PDF/DOCX/XLSX) / 100-question unseen benchmark (`0` overlaps); retrieval `100.0%` Complete R@10 (`60/60`); Profile A deterministic `38.33%` strict (`23/60`), `42.50%` safe (`17/40`); Profile B hybrid `Qwen3-1.7B-Q8_0` `41.67%` strict (`25/60`), `67.50%` safe (`27/40`, `0/10` N4 false answers), net `+12` LLM gain (`0` hurt, McNemar `p=0.000488`); exposed 6 concrete unseen generalization defects (PDF line-wrapping split, XLSX newline citation rendering, A3 under-splitting/false conflict, verifier false-acceptance, non-duration conflicts, exception polarity); human review `BLOCKED_NOT_PERFORMED` |
| 10.1d | 05.2 remediation & validation | Targeted Generalization Remediation, Format-Independent Evidence & Locked Fresh Validation | Complete (**PART 11 `BLOCKED`**; Draft PR; release gate `BLOCKED`): eliminated `6/6` counterfactual defects (`D1`–`D6`), `14/14` format-invariance/metamorphic PASS, `193` deterministic tests + seccomp PASS, `0` Bandit high findings; froze revised app (`c97ec48e`) before authoring genuinely new domain-disjoint 20-doc/100-question municipal validation (`max_q_jaccard=0.2812`); fresh locked results: `98.33%` Macro R@10 (`PASS`), `55/60` direct S4 delivery (`PASS`), `0.0%` unsupported claims (`PASS`), `0` fabricated citations & eligibility bypasses (`PASS`), multi-evidence A3 `11/15` A / `12/15` B (`PASS`), Profile A `8/11` targets (`32/60` strict, `37/40` safe `PASS`, `3.783s` p95 `PASS`), Profile B `6/11` targets (`34/60` strict, `35/40` safe, `31.867s` p95, net `+0` LLM gain `p=1.0`); Turkish `A2` paraphrases (`1/15`) and human review (`BLOCKED_NOT_PERFORMED`) remain open blockers |
| 11 | 06 | Documentation & Demo | Blocked pending Turkish paraphrase NLI verification remediation & human review |
| 12 | 07 | GitHub & Release | Planned |

Start from the original FAISS, BM25 and Gradio design. Evaluate model, embedding, reranking and metadata choices using benchmarks, hardware, upstream documentation and licenses. Use synthetic fixtures for offline recovery. No release clearance has been granted.

Part 06.5 verified Linux installations and native FAISS. Part 06.6 delivered 28/30 development answers using span-v2. Part 06.7 span-v3 delivered 19/19 on the earlier observed control and 9/26 on its own frozen control. PART 06.8 restored access to the pinned official model artifacts and verified CPU inference. Its new frozen control delivered evidence for 31/40 answerable examples with 20/20 safe negative-case abstentions. PART 07 proceeded under a conditional transition. The four historical quality failures remain recorded. [PART 06.8 evidence](evidence/remediation-06-8/acceptance-matrix.json)
