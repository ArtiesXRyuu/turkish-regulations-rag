# Notebook recovery map

The primary evidence is deneme3.ipynb. Indices are zero-based. The original notebook defined an ordered notebook flow and relied on cell globals such as docs, chunks and qa_chain. The captured cells remain unchanged. New modules use explicit inputs and return validated records.

| Original file/cell | Original function | New module | New symbol | Recovery status | Changes | Test evidence |
|---|---|---|---|---|---|---|
| deneme3 / 0–1 | Install dependencies, mount Drive, set corpus root | config | load_runtime | REIMPLEMENTED SAFELY | Explicit local config. No shell or Drive setup. | test_config |
| deneme3 / 2 | Walk and parse PDF, DOCX and spreadsheets | ingestion | read_fixture | DEFERRED | New bounded UTF-8 fixture reader only. Real format parsers remain scheduled for Part 04. | test_fixture_boundaries |
| deneme3 / 2 | Clean text and normalize with NFKC | preprocessing | normalize | ADAPTED | Keep NFKC and normalize whitespace while retaining paragraphs. Drop heuristic transcoding and replacement character deletion. | test_unicode_and_whitespace |
| deneme3 / 3 | Split and attach category, filename and generated IDs | chunking, schemas | chunk_text, Chunk | ADAPTED | Keep 500/50 character settings. Detect line-start article headings case-insensitively, isolate articles, and apply an exact overlap within each article. Hard split long unbroken text. Use explicit metadata and deterministic IDs. No injected title prefix. Output is intentionally not byte-identical to the historical recursive splitter. | test_article_headings_and_metadata, test_character_limit_and_exact_overlap |
| deneme3 / 4 | Embed and build FAISS | planned embeddings and vectorstore | IndexMetadata contract in schemas | DEFERRED | Historical model ID only. No runtime adapter or stored index. | test_metadata_validation |
| deneme3 / 4 | Reload serialized index | — | — | EXCLUDED FOR SECURITY | No historical index loading. | Static scan |
| deneme3 / 5 | Configure DeepSeek Transformers model | generation | Generator | DEFERRED | New protocol only. Preserve historic settings in config, no model lifecycle code. | test_retrieval_and_generation_contracts_with_doubles |
| deneme3 / 6 | Combine dense and sparse rankings, submit prompt | retrieval, generation | Retriever, Generator | DEFERRED | Preserve original parameters and prompt evidence. New protocols expose ranked evidence, then generation. No ensemble or generation implementation. | test_retrieval_and_generation_contracts_with_doubles |
| deneme3 / 7–8 | Ask a question, show filename/page and maintain UI state | planned ui | — | DEFERRED | CLI only validates offline configuration. No server or citation rendering. | test_cli |
| Alternative KKU notebook / 3, embedder.py and experimental UI cells | Unsafe archive, pickle and public share paths | — | — | EXCLUDED FOR SECURITY | Keep Part 01 exclusions. | Static scan |

## Technical interpretation

Part 06 keeps the original retrieval roles and weighted RRF reference. It adds Turkish query analysis, explicit pre-ranking metadata filters, component score provenance, and optional reranking. Historical EnsembleRetriever behavior remains version-unknown. The fixed 17-chunk profile was used for ablation. No pretrained reranking ran. See [retrieval architecture](retrieval-architecture.md) and [ablation](retrieval-ablation.md).

Part 05 retains the original article-aware practice and the Part 03 frozen implementation. It adds a coordinate-aware projection, controlled token windows and parent-child chunking, explicit CPU providers, synchronized vector/BM25 reconstruction, and index compatibility and cache handling. The original BERT pooling and revision are unverified. Neither native FAISS nor a real embedding model was exercised. See [chunking strategies](chunking-strategies.md) and [index architecture](vector-index-architecture.md).

Part 04 restores the original PDF, Word and spreadsheet ingestion capability through independent adapters. It adds source coordinates, Turkish structure, explicit parser states and a separate review registry. Fixtures verify the new adapters. Original notebook parsers and raw corpus data were not imported. See the [ingestion implementation](document-ingestion.md).

Part 03 extends this Part 02 map. In cells 3, 4, 6 and 7, shared chunk IDs, BM25, explicit rank fusion, an in-memory dense adapter and structured source output are now implemented in the synthetic baseline. Native FAISS verification is BLOCKED. Cell 5 real generation and cell 8 UI remain deferred. See the [baseline pipeline](baseline-pipeline.md) for current behavior, source references and executed tests.

The notebook supplies no custom length function to the recursive character splitter. Upstream TextSplitter defaults to Python len, so the historic settings describe characters (Python Unicode code points), not bytes, words or tokens. The installed historical dependency version is unknown. [Upstream splitter implementation](https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/base.py)

Cell 6 uses EnsembleRetriever with weights 0.7 and 0.3 and a limit of 4 on each input. Current upstream documents weighted reciprocal rank fusion, consistent with the notebook's API. Exact historical implementation, fusion constant, deduplication defaults and final context count remain UNKNOWN because the notebook has no locked version. The FAISS index type, metric, embedding dimension and selected revision also remain UNKNOWN. [Upstream ensemble reference](https://reference.langchain.com/python/langchain-classic/retrievers/ensemble/EnsembleRetriever)

Cell 5 requests do_sample=False. Temperature 0.3 is a sampling parameter and does not activate or control sampling under that setting. Beam settings and actual runtime warnings are unverified. [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

## Data contracts

Document identity, institution, title, document type, status and source byte digest are required. Source URL, version, effective dates and timestamp may be absent. Dates use date values and retrieved_at requires a timezone. Chunk pages are optional and one-based when supplied. The article, section and parent identifiers may be absent. Chunk digests are over UTF-8 chunk text. Index metadata requires positive dimensions and nonempty model, metric and index identifiers. Model revision can be absent. These are in-memory records. Persistence, cross-document versioning and model compatibility are later work.
