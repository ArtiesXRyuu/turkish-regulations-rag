# RAG Chatbot roadmap

| Part | Stage | Scope | Status |
|---|---|---|---|
| 01 | 02.1 | Security Clearance & Working Copy Preparation | Complete |
| 02 | 03.1 | Notebook Recovery & Refactoring | Complete, verified offline on Windows |
| 03 | 03.2 | Baseline RAG Pipeline | Synthetic baseline and native Linux FAISS verified (B02 PASS) |
| 04 | 04.1 | Advanced Document Ingestion | Accepted; synthetic parsers verified in bundled Windows runtime |
| 05 | 04.2 | Chunking, Embedding & Vector Index | Synthetic lifecycle and native FAISS verified; I03 blocked by model artifact access |
| 06 | 04.3 | Hybrid Retrieval & Reranking | Synthetic ablation verified; pretrained reranking blocked |
| 06.5 | 04.3 remediation | Runtime Remediation & Retrieval Quality Stabilization | PLANNED — NOT STARTED |
| 07 | 04.4 | LLM Integration & Grounded Generation | Planned |
| 08 | 04.5 | Gradio UI & Operational Security | Planned |
| 09 | 05.1 | Automated Testing & Security | Planned |
| 10 | 05.2 | RAG Benchmark & Performance | Planned |
| 11 | 06 | Documentation & Demo | Planned |
| 12 | 07 | GitHub & Release | Planned |

Start from the original FAISS, BM25 and Gradio design. Evaluate model, embedding, reranking and metadata choices using benchmarks, hardware, upstream documentation and licenses. Use synthetic fixtures for offline recovery. No release clearance has been granted.

Part 06.5 verified Linux installations and native FAISS, reduced false abstention to 8/30 under matched conditions, and passed the synthetic control and Linux regression checks. I03 and H01 remain blocked by model artifact access. PART 07 is blocked pending the required pretrained comparisons and their review. See [Part 06.5 runtime remediation](docs/runtime-remediation.md).
