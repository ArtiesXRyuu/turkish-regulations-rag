# Repository-safe technical plan

The original technical plan PDF was unavailable. This working plan reflects the documented roadmap, the staged prompts and verified local evidence. Remaining future stage criteria are operational targets, not a transcription of missing PDF text. The user supplies detailed future prompts.

| Part | Work | Acceptance or planned evidence |
|---|---|---|
| 01 | Security clearance and working copy | S01–S08: source integrity, backup evidence, safe transfer, provenance, scan, original parameters, roadmap and next-stage decision. |
| 02 | Notebook recovery and refactoring | R01 environment/imports, R02 recovery and unit tests, R03 evidence and limitations. |
| 03 | Baseline RAG pipeline | B01 end-to-end synthetic flow, B02 actual FAISS and BM25 with safe reproducible index, B03 actual/test model separation. |
| 04 | Advanced ingestion | D01 parsing and source location, D02 duplicates and versions, D03 eligibility and data governance. |
| 05 | Chunking, embedding and vector indexing | I01 metadata and compatibility, I02 determinism and change detection, I03 comparative Turkish development-set experiments with actual embeddings. |
| 06 | Hybrid retrieval and reranking | H01 model-backed mode ablation, H02 comparable rank and latency measures, H03 optional reranker policy. |
| 06.5 | Runtime remediation and retrieval stabilization | Resolve dependencies, rerun regressions and measure B02/I03/H01. Reduce false abstention without accepting unsupported evidence. Planned, awaiting detailed authorization. |
| 07 | LLM integration and grounded generation | Explicit model runtime, source-constrained answers, real citations and calibrated abstention on authorized data. |
| 08 | Gradio UI and operational security | Verify the real user flow, private defaults, local input boundaries, session separation and failure handling. |
| 09 | Automated testing and security | Run regression, adversarial input and privilege/resource isolation checks. Document platform limits. |
| 10 | RAG benchmark and performance | Use an independent evaluation set. Compare retrieval, citations, groundedness, abstention, resource use and latency. |
| 11 | Documentation and demo | Provide reproducible instructions and a synthetic or rights-cleared demo with known limits. |
| 12 | GitHub and release | Review release rights, security, reproducibility and approvals. Obtain separate authorization for merge, release or visibility changes. |

The authorized private migration is an exception for source transfer. It does not change release gates.
