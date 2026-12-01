# Synthetic baseline pipeline

## Scope and relationship to deneme3

Part 03 connects Part 02 fixture ingestion, NFKC normalization, article segmentation and metadata to an explicitly invoked CPU pipeline. Cell 3 is the historical 500 character size and 50 character overlap reference. The adapted article windows can differ from legacy LangChain chunks. Cells 4 and 6 supply the FAISS/BM25 architecture and historical top-k and weights. Cell 5 remains a reference for the pretrained DeepSeek model and its 4-bit CUDA, float16 compute, 150 new tokens, temperature 0.3 and disabled sampling settings. The historical embedding reference is dbmdz/bert-base-turkish-cased. All native LLM inference is NOT RUN.

```text
Catalog -> bounded UTF-8 fixture input -> NFKC -> article chunks
        -> hash embeddings and dense search / BM25
        -> weighted rank fusion -> bounded context
        -> extractive test adapter -> source validation -> JSON
```

The schema, chunker, preprocessing and input helpers are reused. The text Generator protocol remains compatible through the extractive adapter's generate method. The pipeline uses a structured quote extension to validate explicit source claims. A future adapter can implement that boundary first and gain separate grounding evaluation before serving factual responses.

## Fixtures and identities

Five cataloged fictional documents produce 14 chunks. The collection has a blank document, two byte-identical long documents with distinct provenance, and two documents with similar article headings, different facts, version/date metadata and clauses. The fixture manifest records input paths, SHA-256, article expectations, purposes, IDs and generated chunk lists. The ID is SHA-256 of canonical JSON containing catalog version, canonical relative path and the source byte hash. Existing chunk IDs incorporate document identity, sequence position, page and content hash via SHA-256. Separate documents preserve separate citations even for identical text. Both rankers and context share the same chunk IDs. Duplicate IDs are rejected. Page and URL remain absent for these fixtures.

## Retrieval

- Embedding is a test double. Unicode Turkish-aware tokens hash into 128 SHA-256 buckets, counts are L2 normalized and blank inputs become zero vectors. The same function embeds a query and a document batch. Validation checks finite values, row count and dimension. Collisions and lexical matches are expected and provide no measure of semantic quality.
- The staged native adapter lazily imports faiss and NumPy. It builds an in-memory CPU IndexFlatIP from float32 rows and searches with higher inner product first. L2 normalization makes the nonzero hash vectors comparable by cosine. Result positions are mapped to chunk IDs and invalid positions and nonfinite scores are excluded. All rows are considered for deterministic tie resolution at the cutoff on this tiny corpus. Native execution is BLOCKED. The independent verified Python dot product profile is explicitly labeled PYTHON_DOT_PRODUCT_TEST_DOUBLE.
- The standard library BM25 implementation scores unique query terms. IDF(t) = ln(1 + (N-df(t)+0.5)/(df(t)+0.5)). Contribution = IDF(t) × tf × (k1+1) / (tf + k1 × (1-b+b × length/average_length)). The baseline uses k1=1.2 and b=0.75, with unmatched rows omitted. NFKC and Turkish I→ı and İ→i mapping precede lowercasing. No morphology is applied. This implementation has its own positive IDF variant and does not use the rank-bm25 package.
- Dense and sparse use k=4, and hybrid adds 0.7/(c+r_dense) and 0.3/(c+r_sparse) for present one-based ranks. c is configurable and defaults to 60. The historical version and constant remain unknown. Duplicate IDs inside a list contribute only the first occurrence. Scores on incompatible raw scales are never added. Ties sort by chunk ID. Ranks are retained in output.
- The context default admits up to 8 unique chunks within 4000 text characters. This accommodates the union of both rankers' four results. In the first integration run the four-result context displaced a valid sparse hit due to a hash collision. The expanded context preserves the sparse hit and the original per-leg settings. This change targets synthetic validation and is not a retrieval quality optimization.

## Context, quotes and abstention

Context includes chunk metadata, document title, version, article and any known page or URL. The budget counts whole chunk text and skips chunks that would exceed the remaining budget. It does not count serialization or metadata overhead. The test adapter matches significant query tokens and can constrain evidence to a numbered MADDE. It quotes only chunks that contribute a missing token, and abstains if the resulting context does not cover all meaningful terms. This is a conservative lexical rule with a small fixed stop list for the fixtures. It does not handle Turkish morphology, proposition-level relevance or production groundedness. An empty context and an unsupported query produce INSUFFICIENT_EVIDENCE. Unknown, repeated or nonmatching source quotes are rejected as ERROR. Document content is treated as text data. No document instructions are interpreted as commands.

## CLI and reproduction

From the project root with the package installed:

```powershell
.venv/Scripts/python.exe -m rag_chatbot --help
.venv/Scripts/rag-chatbot.exe --check-config configs/baseline.yaml
.venv/Scripts/python.exe -m rag_chatbot build-index --config configs/baseline.yaml
.venv/Scripts/python.exe -m rag_chatbot query --question "MADDE 2 Zümrüt kartı nedir?"
.venv/Scripts/python.exe -m rag_chatbot query --question "Zümrüt ve Kehribar" --method hybrid
```

The CLI rebuilds in memory for each invocation. It writes JSON to stdout. The build-index subcommand is the index entry point. No saved pickle, FAISS file or legacy index is loaded. The default dense profile is the Python test double. Passing --backend faiss explicitly requires native dependencies and reports a CLI error if unavailable. There is no automatic fallback from native FAISS. Use --fixtures and --config to supply paths to the project-controlled fictional inputs. Answer output records the backend, retrieval mode, TEST_DOUBLE generation, ranked candidates, context IDs and source quotes.

## Evidence and stage gates

The [baseline evidence](../evidence/baseline/) contains real CLI manifests, answers, ranked hits, test output and environment versions. Two separate build commands emitted identical JSON. Known, multiple-source, unrelated and partially supported queries produced 1, 2, 0 and 0 citations respectively. Unit tests also reject forged IDs and mismatching quotes. The final suites selected 22 tests. 20 passed, 0 failed and 2 native FAISS tests were skipped. One direct test verifies BM25's score and Turkish cases and five integration tests passed in the synthetic profile. Coverage is NOT RUN because neither the installed environment nor the existing bundled interpreter has coverage. No retrieval benchmark or semantic model evaluation was performed.

B01 and B03 passed on the synthetic profile. B02 is BLOCKED by native FAISS verification. Part 04 readiness is CONDITIONAL. Independent synthetic ingestion work can proceed after approval. Acceptance of the full retrieval baseline requires installing verified native dependencies and passing both native tests. Real corpus rights, token revocation, Linux and real LLM validation remain open. Later comparisons should change platform, parser, chunking, embedding, fusion and generation variables explicitly against this versioned evidence.

PowerShell verified matching source manifests before and after development (952 primary entries plus one historic presentation). Final static checks covered 50 project files, including evidence and snapshots, excluding generated build and virtual environment files. The scan found zero credential pattern matches and zero targeted unsafe constructs in application sources. All five fixture byte hashes, the config digest and the three preserved snapshot hashes matched. The scan is pattern based and does not establish credential revocation.

## Technical references

Reviewed on 2026-12-01.

- [FAISS CPU 1.13.2 release artifacts](https://pypi.org/project/faiss-cpu/1.13.2/#files) confirms a CPython 3.12 Windows x86-64 wheel and publisher checksum. Candidate reviewed for compatibility. No native dependencies were resolved or pinned locally.
- [FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) describes the flat inner-product index chosen for exact search.
- [rank-bm25 0.2.2](https://pypi.org/project/rank-bm25/0.2.2/) describes an available BM25 implementation and its tokenization boundary. The offline baseline implements BM25 directly.
- [Robertson and Zaragoza, 2009](https://doi.org/10.1561/1500000019) provides the BM25 model reference.
- [Cormack, Clarke and Büttcher, 2009](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) provides the RRF formula. [LangChain EnsembleRetriever](https://reference.langchain.com/python/langchain-classic/retrievers/ensemble/EnsembleRetriever) supports historical interpretation, with exact legacy dependency version unresolved.
