# Evidence assessment

The `span-v1` and `span-v2` policies are opt-in and run with the seven approved fictional documents. They evaluate evidence for an extractive workflow. Identifier matching and lexical coverage alone cannot establish entailment.

1. Corpus eligibility is established through pinned fixture manifests, byte hashes and a synthetic rights and status review. Index construction rejects records with an excluded status or wrong institution or eligibility.
2. Metadata constraints define which chunks are searched. The support policy also respects an explicit article filter on each source span when a chunk intersects multiple articles.
3. Dense and sparse rankings and optional reranking only order eligible chunks. Candidate scores carry provenance and do not encode answer certainty.
4. The context limits select the candidate chunks. A request with coordinated propositions needs support for each proposition. A witness can come from a separate source if the propositions warrant it.
5. Assessment matches text in a sentence, its limited structural scope, or a complete table row. It preserves article, paragraph, clause, literal numeric and date anchors. It checks for a requested value type, such as a work-day duration, distinct from matching subject words. The matching rules use Turkish casing, a bounded suffix set and a small glossary. Article headings and introductory text can contribute scope from the same article. Table row grouping follows actual table, worksheet and row metadata.
6. Conflicting values or polarities within the candidate pool and detectable explicit exceptions or negative requests lead to abstention. A matching negative declarative source sentence can support a positive yes/no question. Each delivered span is a byte-decoded substring of an eligible indexed chunk, with absolute offsets in the normalized document projection. A context entry lists these in `support_spans`; its `source_span` is the enclosing chunk, and its displayed text joins the assessed substrings.

The heuristic leaves paraphrases, underspecified roles and descriptive qualifiers unresolved when they lack a matching witness. It does not resolve cross-document version lineage or infer semantic equivalence between conflicting worded values. The reported checks cover observed synthetic negative and filtering cases, not arbitrary legal language. Exception-aware support and general semantic contradiction detection remain future work. Evaluation code loads ground truth separately and scores it after source selection. The retrieval engine receives only the question, policy and any explicit filters.

## Part 06.6 span-v2

`span-v2` preserves span-v1 and adds only bounded, opt-in behavior: a small administrative paraphrase glossary, two exact missed-exam rewrites, canonical health-excuse and ceremony wording, and removal of `uzun` only when it structurally qualifies a paragraph. Query expansion adds controlled canonical variants for three observed retrieval gaps. Explicit Word and Excel mentions may derive a `docx` or `xlsx` metadata filter; a conflicting caller filter fails closed. No question ID, expected source, or gold span is visible to runtime retrieval.

On the frozen development set, span-v2 delivered 28/30 answerable spans and abstained on all four unsupported questions. The two remaining cases request an `aday` or `stajyer` role that is absent from the source; tests require continued abstention. The previous control reached 11/11 answerable and 7/7 unsafe abstention. The new once-run control reached only 8/19 answerable span delivery, despite Recall@4 of 1.0, and safely abstained on 7/7 unsupported, conflicting, or ineligible cases. This is evidence that the conservative gate does not generalize to all novel phrasings; it must not be described as production-ready.

## Part 06.7 span-v3

`span-v3` is a separate opt-in profile. It retains every span-v2 rule and adds productive `-daki/-deki` handling, one consonant-mutation repair used by ordinary Turkish morphology, scoped removal of question/passive/container wording, ISO-date recognition inside timestamps, and bounded `giriş/kapı` and `işlem/adım` concept groups. It does not use question IDs, labels, expected sources or similarity as entailment.

The profile preserves the development result at 28/30 with 4/4 unsafe abstentions and the previous control at 11/11 plus 7/7. It remediates the PART 06.6 control from 8/19 to 19/19 while retaining 7/7 safe abstentions. A newly frozen 36-question control was then run once: ranking Recall@4 remained 1.0, but exact span delivery was only 9/26; all 10 unsafe cases abstained. The failed 80% target is retained without post-result tuning. The evidence layer therefore remains experimental and not production-ready.

## Part 06.8

See [structured source evidence](semantic-evidence-architecture.md) for the optional source-unit, requirement, verification and decision interfaces. Historical span profiles and control manifests are preserved.

## PART 07 independent verification

The retrieval evidence decision and original span profiles are preserved. Grounded generation treats unresolved retrieval units as provisional candidates and validates every final answer part independently. See [claim verification](claim-verification.md).
