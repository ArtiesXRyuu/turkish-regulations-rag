# Vector index architecture

## Trusted inputs, synchronization and filtering

The development CLI permits only the approved synthetic profile. The Part 04 manifest digest is pinned in the project-owned configuration and semantic validation is rerun. Only eligible TEST_ONLY, synthetic, conflict-free, nonduplicate, successfully parsed records enter the projection. Source bytes are rehashed before parsing. The separately approved supplement has exact filenames and byte digests. Raw university content, untrusted saved indexes and user-supplied native binaries are not inputs to this CLI.

A single ordered child/flat chunk sequence provides the vector rows and BM25 input. Chunks and parent links are validated first. Vectors must be one per child, finite, correctly dimensioned and L2 normalized or zero. Duplicate IDs and contradictory source records are rejected. BM25 and RRF match the Part 03 algorithm and parameters. Filtering exact candidate sets before ranking builds a restricted BM25 ranker and uses exact dense search over the same subset. All returned IDs therefore refer to the authorized subset. Subset BM25 uses subset document frequencies and lengths. This implementation trades scalability for correctness on the tiny corpus.

Native mode uses CPU IndexFlatIP, contiguous float32 inputs, exact candidate enumeration, invalid index position filtering and ties ordered by chunk ID. Inner product is higher-is-better. This is a new index choice and does not establish the original notebook metric. Native mode is BLOCKED. The tested Python mode is explicitly a test double and cannot satisfy B02.

## Index manifest

The manifest is deterministic JSON. It identifies schema/index versions, profile, corpus and source version records, document and chunk hashes, chunking policy, provider and model identity, tokenizer, dimension, normalization, distance, native library and index type if available, configuration and vector digest. It also binds the ordered chunk IDs and BM25 settings. The index identifier hashes canonical JSON excluding the identifier itself. No wall-clock timestamp enters deterministic identity. Compatibility is checked against a fresh index built from the current trusted corpus and validated vectors.

There are no native binary index files to trust or load. A JSON digest detects unintentional corruption but is not authentication. The design rebuilds from controlled local sources. No actual numeric benchmark claims are derived from the synthetic test encoder.

## Execution

Run these commands from the project root with the document dependencies available:

```text
python -m rag_chatbot build-chunks --strategy article
python -m rag_chatbot build-chunks --strategy token --token-size 64
python -m rag_chatbot build-vector-index
python -m rag_chatbot validate-index --manifest evidence/indexing/index-manifest.json
python -m rag_chatbot index-changes --strategy token --token-size 64 --manifest evidence/indexing/index-manifest.json
python -m rag_chatbot query-index --question Çizelge --strategy parent-child --filter document_type=xlsx --parent-budget 500
python -m rag_chatbot validate-cache
python -m rag_chatbot build-vector-index --cache --activate
python -m rag_chatbot evaluate-embeddings
```

Existing build-index and query commands still run the frozen Part 03 flow. Part 04 local registry commands remain available. Native runs require an explicit --backend faiss. A local model evaluation requires --model-spec with a reviewed descriptor in the ignored .rag-models folder. That descriptor contains spec and files fields. The snapshot directory is named by the descriptor byte SHA-256 and the suffix -snapshot. Files are supplied from an authorized trusted source, with no downloader or credentials in the application.
