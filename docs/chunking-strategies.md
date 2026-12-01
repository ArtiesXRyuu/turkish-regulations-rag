# Part 05 chunking and development comparison

The frozen Part 03 configuration, fixture catalog and evidence are separate. Strategy A invokes the existing 500/50 character chunker on a canonical projection of the approved Part 05 document blocks. Outputs on this corpus are not compared byte for byte with the legacy Colab notebook. The 14-chunk Part 03 baseline remains the default production-facing reference for later development.

## Strategies and identity

- **Article** uses the original NFKC and existing adapted article boundary and character overlap logic. Source locations are mapped back from projected text.
- **Fixed windows** test 256/32, 384/48 and 512/64. The additional 64/8 window exposes overlap behavior in the small corpus. The offline tokenizer counts non-whitespace units, explicitly identified as a test double. Counts are not model tokens. The actual offset adapter can be selected only with a verified local model and fast tokenizer. It reserves special-token headroom, rejects unreliable offsets and never silently truncates. The encoder also independently checks the full model input, including instructions.
- **Parent-child** groups neighboring article, section or table blocks. A child is a paragraph, clause, bounded window or table row. Parent context retains the header and cell locations, while child metadata carries row and column details. Parents cannot cross source identities. Context can include a parent once if it fits the remaining budget, otherwise a fitting child. Parent blocks are not indexed as children.

The projection is normalized nonempty blocks joined with a single newline. Spans are half-open character offsets in this projection, not offsets in PDF or Office binary bytes. Every chunk records all intersecting source positions and exposes a scalar location only when the represented blocks agree. The identity hashes the source record, version, file digest, chunker and tokenizer config, start/end span, content hash, and parent identity. Unknown metadata stays null. A stable sibling ordinal is available within the ordered child list.

## Dataset and measurement

The versioned dataset contains 34 independent fictional Turkish questions against seven documents. Three sources are pinned Part 04 TEST_ONLY PDF, DOCX and XLSX records. Four named fictional supplements pass byte pinning and the same registry policy. Fourteen Part 04 records are excluded before parsing/indexing. The question labels were created before scoring and refer to document basename, article and a unique projected text span. Cross-strategy chunk IDs are not relevance labels.

The 30 answerable questions include direct, paraphrased, inflected, clause, annex, temporary article, long article, table and multisource prompts. Four unsupported/insufficient questions are tracked separately and have no rank metrics. Recall@k is unique covered targets divided by expected targets. MRR@k averages the reciprocal rank of the first target-covering chunk. nDCG@k discounts a binary gain only when a result adds an unseen target and normalizes by the ideal gains for the target count. Target spans must be fully contained. Duplicate chunks cannot create new gain for a previously covered span.

All reported profiles use the same 128-dimensional hash embedding, Python exact dot-product test backend, BM25 implementation and weighted RRF settings. The tested variable is the chunking profile. Tests score retrieved children without parent expansion. Larger chunks can contain more targets and the three largest lexical windows fit each fixture into a single chunk. Treat this as a granularity tradeoff in a small development set. The measurements do not select a production strategy. Part 10 needs a separate evaluation set.

[Dataset](../data/evaluation/questions.v1.json) · [Measured comparison](../evidence/indexing/chunking-comparison.json)
