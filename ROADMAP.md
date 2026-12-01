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
| 07 | 04.4 | LLM Integration & Grounded Generation | Planned |
| 08 | 04.5 | Gradio UI & Operational Security | Planned |
| 09 | 05.1 | Automated Testing & Security | Planned |
| 10 | 05.2 | RAG Benchmark & Performance | Planned |
| 11 | 06 | Documentation & Demo | Planned |
| 12 | 07 | GitHub & Release | Planned |

Start from the original FAISS, BM25 and Gradio design. Evaluate model, embedding, reranking and metadata choices using benchmarks, hardware, upstream documentation and licenses. Use synthetic fixtures for offline recovery. No release clearance has been granted.

Part 06.5 verified Linux installations and native FAISS, reduced false abstention to 8/30 under matched conditions, and passed the synthetic control and Linux regression checks. Part 06.6 preserved that baseline, added an opt-in span-v2 profile, reached 2/30 false abstentions and 0.933 exact span recall on the development set, and passed 69 regression tests. The new frozen control exposed a generalization gap: 8/19 answerable questions delivered exact spans while all 7 unsafe scenarios abstained. Active Cloud proxy policy still blocks official model artifacts, so I03 and H01 remain blocked and PART 07 is not ready. See [runtime remediation](docs/runtime-remediation.md).
