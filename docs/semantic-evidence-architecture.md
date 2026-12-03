# Structured source evidence

`semantic-evidence-v1` is an opt-in evidence policy. Index and metadata rules restrict candidates before retrieval. FAISS, BM25, reciprocal rank fusion and the optional reranker establish ordering. Evidence assessment considers eligible source units with complete spans, then checks whether selected units jointly satisfy the question.

The policy constructs separate requirements for recognized coordination. It preserves article, paragraph, clause, document type, explicit roles, dates, numbers, time units and visible scope markers. Existing source segmentation supplies sentences and clause locations. Units can include same-article headings, preceding scoped sentences and headers from the same table and worksheet. Returned source offsets index the normalized document projection by Unicode character. Table cells carry row and column coordinates.

Local NLI is optional. A typed value or bounded noun phrase from the source fills one recognized slot in a proposition while retaining the rest of the question. Unresolved slots, excess pair budget and low confidence lead to abstention. Explicit safety constraints and conflicting literal values apply before probability-based acceptance. The structural profile has bounded Turkish morphology and relation matching. Pronoun resolution, legal exceptions, comprehensive syntax and cross-version conflict discovery beyond the candidate pool remain limited.

The `evidence_decision` object exposes a query digest, status, reason, candidate IDs, verified pair count, and validated units. Validated units preserve document/version IDs, eligibility, effective intervals, metadata, exact spans and support method. The legacy `status` and evidence schema continue to serve earlier callers. The structured decision can also indicate ineligible, conflicting, ambiguous or model-unavailable results. Offsets and eligibility are checked independently during evaluation.

The default search profile stays unchanged. A reproducible experimental invocation is:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python -I -B -m rag_chatbot retrieve --config configs/retrieval-part-06-8.yaml \
  --embedding-descriptor part-06.7-bert.json \
  --question 'Gözlem stajı kaç iş günü sürer?'
```

Add `--nli-descriptor part-06.7-nli.json` to require NLI for this invocation. The CLI isolates heavyweight reranker and NLI calls in spawn workers, with separate model-load and scoring deadlines. A stopped or failed model worker cannot amend the index or publish a descriptor. A failed reranker preserves fusion order. When NLI is required and unavailable the policy withholds evidence.

The final control is an author-created, frozen synthetic evaluation with separately stored relevance and source-support labels. Corpus, configuration and label hashes and fixed thresholds are in its [manifest](../evidence/remediation-06-8/frozen-control-manifest.json). Retrieval and gold-span containment remain separately reported. Exact boundary equality and partial overlap are also measured. This decision contract is prepared for later grounded generation and independent claim verification.

[Google Research on sufficient context](https://research.google/pubs/sufficient-context-a-new-lens-on-retrieval-augmented-generation-systems/) · [Pinned multilingual NLI model](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c) · [Extractive QA and source offsets](https://huggingface.co/docs/course/chapter7/7)
