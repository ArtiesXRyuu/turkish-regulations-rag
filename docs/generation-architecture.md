# Local grounded Turkish generation

`rag-chatbot answer` is a synthetic-corpus research interface. The approved PART 06.8 retrieval profiles, document registry, BM25 and FAISS contracts remain available. The recommended real path uses Turkish BERT, article-aware chunks, weighted reciprocal rank fusion and zero reranker calls. The existing `query` command retains its extractive test double.

## Answer path

1. Bound and analyze the question. Resolve institution, explicit article and clause, document type, effective date and other metadata filters.
2. Run the retrieval engine. Keep the ranked candidates and prior validated spans distinct. Recheck effective status and scan bounded eligible source units for disagreements.
3. The conservative path exposes only prior validated units. Recovery can expose eligible, relevant, complete unresolved units. Ranking and eligibility do not confer support.
4. The worker applies the pinned Qwen template in non-thinking mode. It selects immutable Turkish propositions using a bounded JSON status and one citation ID per independently derived question part.
5. The application validates the JSON, source projections, optional quoted text and offsets, source versions and scope. A separate typed/structural verifier checks each required question part against its exact cited proposition.
6. Code renders the accepted source text and its scope as plain Turkish text with trusted citations. Incomplete, disputed and unsupported results abstain. Runtime failures have separate status values.

The interface has DISABLED, TEST_DOUBLE and LOCAL_PRETRAINED modes. Generation never falls back to a second provider. Request-level diagnostics include retrieval, model and validation timings plus observed output format. Test-double mode selects independently supported units without neural generation. The legacy extractive baseline remains runnable through its previous entry point and through the matched evaluation.

## Bounded execution

The JSON-compatible versioned configuration uses 2,048 total tokens, 256 reserved output tokens, three claims, 12 source units and six source documents. A whole unit fits or triggers abstention. The pinned tokenizer counts the rendered chat template, metadata, system prompt, question and source data. A separate hard process deadline covers tokenization and generation. A hard load deadline covers verification, imports and initialization. Parent-side validation uses a bounded row and claim budget and a cooperative elapsed-time check. Closing the native worker terminates or kills it as needed. The worker can be reused across queries.

The Transformers provider checks cgroup and system memory before loading, uses CPU inference mode, local files, an exact snapshot inventory and pinned runtime versions. Greedy decoding has no sampling and there are no model repair retries. BF16 is selected only with advertised support, otherwise FP32 is used with a higher memory requirement.

## CLI

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

.venv/bin/python -m rag_chatbot answer --mode TEST_DOUBLE --backend python-test-double \
  --allow-undated-fixtures --question 'Kayıt yenilemede hangi belge verilir?'

.venv/bin/python -m rag_chatbot answer --mode LOCAL_PRETRAINED \
  --embedding-descriptor part-06.7-bert.json --allow-undated-fixtures \
  --question 'Kaçırılan sınavın yerine yapılan oturum haftanın hangi gününde?' --format json
```

Use `--path conservative` for the validated-evidence-only experiment. `--config` selects the retrieval profile, `--generation-config` selects the bounded generation profile, and `--timeout` overrides the per-generation hard deadline within configured limits. `--filter effective_on=YYYY-MM-DD` requests a dated decision. Legacy undated fixtures require explicit opt-in and carry an effective-status caveat. Questions about the current or effective rule never use that opt-in.

See [grounded generation evaluation](grounded-generation.md), [citation validation](citation-validation.md) and [claim verification](claim-verification.md).
