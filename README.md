# turkish-regulations-rag
Retrieval-Augmented Generation chatbot project for Turkish university regulations and administrative documents, focusing on semantic search, document processing, and source-grounded question answering.

## Project status

Version 0.5.0 is a synthetic research and development baseline for Kırıkkale University regulations. Parts 01, 02 and 04 were accepted. Parts 03, 05 and 06 retain open criteria for actual FAISS (B02), pretrained embedding comparison (I03), and actual reranker ablation (H01). The historical desktop run passed 58 of 60 selected tests with two native FAISS skips. Real corpus use and LLM generation are unverified.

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

```text
python -I -B -m unittest discover -s tests/unit -v
python -I -B -m unittest discover -s tests/integration -v
```

The core uses standard-library dependencies. Document parsers, native FAISS and pretrained runtimes are separate. `requirements-documents.txt` records a verified bundled Windows graph. Platform-specific resolution for the target Cloud environment is still needed. Model-free tests report optional dependency skips; do not count skips as passes. No model downloads are part of setup.

## Security, blockers and roadmap

Keep credentials, actual records, untrusted indexes and model caches outside Git. Verify usage rights, effective status and personal data before approving any actual document. No training or mandatory GPU is required. The historical credential revocation remains unverified. The synthetic lexical evidence gate had 22 wrong abstentions across 30 answerable questions and must be improved and revalidated.

See the [roadmap](ROADMAP.md) and [Cloud handoff](docs/cloud-handoff.md) for the planned Part 06.5 and outstanding B02, I03 and H01 checks. Start the next phase only with user authorization. This private migration is not a release.

## License

[MIT License](LICENSE). Newly authored application code, synthetic fixtures and original documentation only. Excluded: legacy/sanitized/, historical notebook-derived material with unresolved rights, actual regulation corpora, pretrained models, external datasets and third-party dependencies. Historical provenance must be resolved before public redistribution. See [license scope](LICENSE-SCOPE.md). All third-party terms remain applicable.
