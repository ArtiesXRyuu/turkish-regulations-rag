# RAG Chatbot roadmap

| Part | Stage | Scope | Status |
|---|---|---|---|
| 01 | 02.1 | Security Clearance & Working Copy Preparation | Complete |
| 02 | 03.1 | Notebook Recovery & Refactoring | Complete, verified offline on Windows |
| 03 | 03.2 | Baseline RAG Pipeline | Synthetic baseline and native Linux FAISS verified (B02 PASS) |
| 04 | 04.1 | Advanced Document Ingestion | Accepted; synthetic parsers verified in bundled Windows runtime |
| 05 | 04.2 | Chunking, Embedding & Vector Index | Synthetic lifecycle and native FAISS verified; I03 blocked by model artifact access |
| 06 | 04.3 | Hybrid Retrieval & Reranking | Synthetic ablation verified; pretrained reranking blocked |
| 06.5 | 04.3 remediation | Runtime Remediation & Retrieval Quality Stabilization | Complete; Linux/native FAISS and span-v1 verified, I03/H01 blocked |
| 06.6 | 04.3 refinement | Pretrained Validation & Retrieval Quality Refinement | Partial; span-v2 and quality target complete, model work blocked by Cloud proxy |
| 06.7 | 04.3 validation | Actual Model Validation & Evidence Generalization | Partial; span-v3 remediates known control, fresh control fails target, artifact CDN draft pending |
| 07 | 04.4 | LLM Integration & Grounded Generation | Planned |
| 08 | 04.5 | Gradio UI & Operational Security | Planned |
| 09 | 05.1 | Automated Testing & Security | Planned |
| 10 | 05.2 | RAG Benchmark & Performance | Planned |
| 11 | 06 | Documentation & Demo | Planned |
| 12 | 07 | GitHub & Release | Planned |

Start from the original FAISS, BM25 and Gradio design. Evaluate model, embedding, reranking and metadata choices using benchmarks, hardware, upstream documentation and licenses. Use synthetic fixtures for offline recovery. No release clearance has been granted.

Part 06.5 verified Linux installations and native FAISS. Part 06.6 added span-v2 and reached 2/30 false abstentions with 0.933 exact span recall, but its control exposed a generalization gap. Part 06.7 span-v3 preserved the development and safety results and corrected the known control to 19/19, yet a new frozen control delivered only 9/26 answerable spans while safely abstaining on 10/10 unsafe scenarios. Official metadata and weight hashes are verified, but the observed artifact CDN is not active in the running policy. I03 and H01 remain open and PART 07 is not ready. See [runtime remediation](docs/runtime-remediation.md).
