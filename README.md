# turkish-regulations-rag
Retrieval-Augmented Generation chatbot project for Turkish university regulations and administrative documents, focusing on semantic search, document processing, and source-grounded question answering.

## Project status

Version 0.5.4.dev0 is a synthetic research baseline for Turkish university-regulation retrieval. Native FAISS (B02) and the matched comparison of actual BERT and Qwen embeddings (I03) passed on Linux. The matched BGE reranking comparison (H01) also passed, with reranking disabled by default because of its measured latency. PART 06.8 records NLI experiments and adds an opt-in structured evidence policy. The final synthetic evidence control delivered 31/40 correct source spans and safely abstained on 20/20 negative examples. The 80% evidence target remains open, and PART 07 readiness is blocked. See the [acceptance matrix](evidence/remediation-06-8/acceptance-matrix.json).

## Architecture and layout

Local document intake → source registry and version policy → article chunks → hash test dense retrieval plus actual BM25 → weighted RRF → optional reranking → bounded evidence. The extractive generator is a test double. The repository defaults to CPU, synthetic inputs and disabled reranking and query expansion.

| Path | Contents |
|---|---|
| `src/rag_chatbot/` | Python package, retrieval, registry, safety policies and CLI |
| `configs/`, `data/` | Baseline profiles, synthetic evaluation set and document schema |
| `tests/` | Unit and integration tests, fictional PDF/DOCX/XLSX/TXT fixtures |
| `evidence/` | Historical PART 03–06 results and migration verification |
| `legacy/sanitized/` | Reviewed static notebook references |
| `docs/` | Design, provenance and Cloud handoff |

## Installation and synthetic CLI

Run `bash scripts/setup_cloud.sh` from a compatible Linux CPython 3.12 environment. On Windows, create a CPython 3.12 virtual environment and install from the repository. See the [Cloud setup guide](docs/cloud-environment-setup.md) and [Windows environment evidence](docs/development-environment.md).

```text
python -m rag_chatbot --help
python -m rag_chatbot build-index
python -m rag_chatbot query --question "Zümrüt"
python -m rag_chatbot validate-manifest --input evidence/ingestion/document-manifest.json
python -m rag_chatbot retrieve --question "Pirinç pul" --mode bm25
```

Run from repository root using the installed environment. The final command requires the optional parser profile and uses only the approved synthetic records.

## Testing and optional dependencies

For the pinned local models, optional tests and matched CPU experiments, see [model acquisition](docs/model-acquisition.md). The [structured evidence contract](docs/semantic-evidence-architecture.md) documents the experimental retrieval profile and validation boundaries.

```text
python -I -B -m unittest discover -s tests/unit -v
python -I -B -m unittest discover -s tests/integration -v
```

The core uses standard-library dependencies. Document parsers, native FAISS and pretrained runtimes are separate. `requirements-documents.txt` records a verified bundled Windows graph. The Linux document, vector and CPU model locks were verified in the Cloud environment. Model-free tests report optional dependency skips; do not count skips as passes. No model downloads are part of setup.

## Security, blockers and roadmap

Keep credentials, actual records, untrusted indexes and model caches outside Git. Verify usage rights, effective status and personal data before approving any actual document. No training or mandatory GPU is required. The historical credential revocation remains unverified. The remaining readiness limitations concern source-support quality and generalization on the frozen controls.

See the [roadmap](ROADMAP.md) and [Cloud handoff](docs/cloud-handoff.md) for the measured status and outstanding source-support criteria. Start the next phase only with user authorization. This private migration is not a release.

## License

[MIT License](LICENSE). Newly authored application code, synthetic fixtures and original documentation only. Excluded: legacy/sanitized/, historical notebook-derived material with unresolved rights, actual regulation corpora, pretrained models, external datasets and third-party dependencies. Historical provenance must be resolved before public redistribution. See [license scope](LICENSE-SCOPE.md). All third-party terms remain applicable.

## Local grounded answer prototype

The PART 07 answer command uses a pinned optional CPU model and approved synthetic fixtures. See the [CLI and architecture](docs/generation-architecture.md), [model acquisition](docs/model-acquisition.md), and [evaluation evidence](evidence/generation/acceptance-matrix.json).

## Local Turkish research interface

PART 08 adds an optional loopback Gradio interface with validated source cards, corpus visibility and local CPU inference. Start with the [local UI quickstart](docs/local-ui-quickstart.md). See [operational security](docs/operational-security.md) and the [PART 08 evidence](evidence/ui/acceptance-matrix.json).

## Testing and security

Use the [Pytest and runtime profiles](docs/testing-strategy.md), [reproducible clean installs](docs/reproducible-installation.md) and [PART 09 evidence](evidence/testing-security/acceptance-matrix.json).
