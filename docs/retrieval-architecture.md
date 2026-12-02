# Retrieval architecture

Part 06 reuses the approved synthetic Part 05 chunk and index contracts. The CLI verifies the article 500/50 chunk manifest and the document manifest against Part 05 evidence. It does not reclassify excluded records. Dense-only, BM25-only and hybrid share one candidate population. Effective date filtering requires an explicitly supported active interval. The query's detected institution and document-type mentions are advisory metadata. Explicit CLI filters apply before both rankings. Empty authorized sets produce no fallback to another institution or document type.

Dense scores are higher-is-better inner products using the labeled Python dot-product test backend by default. Native FAISS remains an explicit option. The same normalized 128-dimensional hash provider encodes documents and queries. BM25 is the existing implementation (k1=1.2, b=0.75). Subset BM25 statistics are recalculated on that subset. Weighted RRF sums w/(c+rank) across available ranks. Default weights are 0.7/0.3 with c=60. The original notebook called EnsembleRetriever. Its exact version remains unknown, so the modern implementation is a documented approximation. Each candidate records its raw dense and sparse rank and score, weighted contributions, fusion rank, reranker score if available, and source locations. Raw scores are never added across retrieval algorithms.

Final selection removes duplicate content and same-document spans overlapping at least 85 percent of the smaller span. The final limit is eight records and 4,000 text characters by default. Parents may expand only within the text budget. Multiple article or page locations in one chunk remain a list, with a null scalar when ambiguous. Evidence remains bound to selected chunk IDs. Optional reranking can reorder only the input candidate prefix. Unknown/missing IDs, invalid scores or timeout retain fusion order with an explicit fallback status.

The unexpanded normalized query defines a conservative lexical evidence gate. It uses controlled request words and a small suffix list, and abstains on detected negation. It matches explicitly named articles only within their source spans. This gate does not prove that passages support the requested relation, dates, prohibitions or exhaustive multisource claims. Record false abstention separately from ranking quality. PART 07 must not use the gate as groundedness evidence.

## CLI

Run with the Part 04 document parser profile available:

```text
python -m rag_chatbot retrieve --question "Pirinç pul" --mode bm25 --filter document_type=txt
python -m rag_chatbot retrieve --question "Staj süresi nedir?" --mode hybrid
python -m rag_chatbot retrieve --question "ÖİDB intibak" --mode bm25 --expand
python -m rag_chatbot evaluate-retrieval --config configs/retrieval.yaml
python -m rag_chatbot compare-retrieval --config configs/retrieval.yaml
```

JSON preserves the original query, normalized version, proposed expansion and whether it was enabled. The CLI outputs evidence; it does not generate a user answer. Do not persist personal or secret queries in evidence. Benchmark evidence is synthetic only.

[Official LangChain EnsembleRetriever reference](https://reference.langchain.com/python/langchain-classic/retrievers/ensemble/EnsembleRetriever), reviewed 2026-12-01.

## Part 06.5 evidence policies

The default retrieval configuration retains the historical lexical rule. Select `configs/retrieval-remediation.yaml` to use span-based support on the same ranking profile. Corpus eligibility and metadata filters precede ranking. Soft relevance scores order candidates. The evidence policy evaluates the selected source text, evaluates coordinated propositions separately, and returns exact source offsets. Only assessed spans are delivered as context. See [evidence assessment](evidence-assessment.md) for the answerability boundary.

## Part 06.8

PART 06.8 adds explicit local embedding and verifier descriptors to retrieval. Source-support decisions and eligible ranked candidates have separate fields in the [structured evidence contract](semantic-evidence-architecture.md).
