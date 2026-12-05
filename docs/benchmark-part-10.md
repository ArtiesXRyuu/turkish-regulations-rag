# PART 10 benchmark methodology

The benchmark measures the offline CPU application on 34 authored fiction documents and 120 Turkish questions. It uses 17 files per partition, disjoint document families, 40 answerable and 20 nonanswerable questions per partition, and the same frozen corpus within each compared partition. Each partition has 10 direct, 10 paraphrase, 10 multi-evidence, 10 scope, 8 unsupported, 8 temporal or conflicting, and 4 adversarial controls. The question author worked from the corpus, so shared regulatory constructions and limited source diversity restrict external validity.

## Source and annotation integrity

PDF, DOCX, XLSX and TXT files are processed by the application parsers. The registry records synthetic eligibility, actual dates, source identities and document versions. Active time is fixed at 2026-12-05. A superseded file remains in the frozen corpus for validation and is excluded before indexing. Unknown and future-effective versions are excluded from active retrieval. Parallel active conflicting documents remain discoverable and can trigger a status other than ANSWERED.

The dataset manifest binds the raw files, registry, schema, question text, scoring labels, review sheets and authoring inputs. Each registry item also binds its normalized character projection. Questions contain only an ID and input text. The inference process opens the allowed partition’s questions and document registry. The reporting process opens the gold labels after inference. A separate validation command checks both partitions during benchmark preparation. Freeze integrity checks enforce a specific implementation commit plus digests for the runtime code, generation policy, dataset, final retrieval config and model descriptors. This provides versioning and integrity in one shared research workspace. The authoring and scoring responsibilities were performed by one agent.

## Profiles and reconstruction

A reconstructs historical fixed character windows of 500 characters and 50 characters of overlap. It prefers whitespace boundaries, with the repository’s reviewed equivalent to the original recursive separators, and prefixes the file name and a format category at indexing time. The prefix remains outside source coordinates and citations. The 0.7 dense and 0.3 sparse weights are preserved. A4 caps each leg at four. A raises each leg to ten for the common ranking comparison. IndexFlatIP, the current mean-pooling BERT adapter, stdlib BM25, weighted RRF and the current parser projection substitute for unresolved historical software or configuration details. All generation comparisons use the local Qwen3-0.6B extractor and the same independent source checks and prompt policy. The historical DeepSeek 7B generator was neither acquired nor run.

B runs dense only and C runs sparse only on article-aware chunks. D and E use matching weighted RRF candidate sets. E uses local BGE to rescore at most the first 12 fused candidates. Remaining candidates retain their order. Article-aware, fixed-token, and parent-child strategies use the current repository’s source-coordinate mapping. Token variants use the pinned embedding model’s actual offset tokenizer with 64-token windows and 16-token overlap. The separate BERT/Qwen dense experiment uses matching article-aware chunks.

The development sweep compares three fusion weights and two depths against the fixed historical, token and parent-child alternatives. The observed development data govern selection. The selected profile must preserve source safety before any retrieval or latency gain can be considered.

## Metrics

A chunk covers a target when its version matches and its half-open normalized span fully contains the target. Grade 2 is mandatory direct evidence, grade 1 is relevant but insufficient, and grade 0 obtains no ranking credit. A rank contributes to P@5 or first-hit measures only when it introduces a previously uncovered grade-2 target. Precision divides by five even for shorter rankings. Recall uses covered grade-2 evidence divided by all grade-2 units, averaged by question for macro recall and pooled over units for micro recall. Negatives have no relevance denominator. Complete coverage requires every grade-2 unit by rank ten.

For nDCG, each position receives at most one as-yet uncredited evidence unit with its highest grade, ties by manifest order. Duplicate units gain zero. The gain is 2 to the power of grade minus one, discounted by log2 of one plus the rank. The ideal order sorts all target grades descending. This evidence-level definition adapts standard graded DCG to overlapping RAG chunks. MRR is truncated at ten. Independent hand-computed tests cover rank reversal, duplication, short lists, missing evidence and aggregation.

Answers require every frozen proposition, its scope terms and eligible source-bound citations. Turkish-aware case folding helps compare authored terms. The automated rubric verifies actual quotes and source coordinates, then measures alignment with the expected propositions. Out-of-rubric plausible answers and alternative readings require human adjudication. Published claims and rejected model candidates are preserved separately. Claims with unresolved support remain in the denominator and contribute to the upper bound on unsupported claims. Citation ID validity, location and support are scored separately. An abstention is a deliberate nonanswer. Timeouts, runtime failure, invalid output and budget rejection receive no abstention credit.

Wilson 95% intervals apply to binary counts. Paired percentile bootstrap resamples matched questions 2,000 times with seed 1052. Macro differences are absolute fractions and should be read as percentage-point changes after multiplying by 100. Category counts are small. Questions within a source family can be correlated, so the reported intervals do not estimate inter-university generalization.

## CPU measurements and safety

Runs use two threads, persistent local model instances, session-specific result files and explicit execution budgets. The stage cap is 45 minutes of inference. Individual invocations have a 15-minute ceiling. Generation and reranking workers deny network syscalls using the existing Linux seccomp boundary. The embeddings load exact local safetensors with offline mode enabled. OS filesystem isolation remains an open PART 09 limitation. Fresh model initialization, parsing, chunk building, encoding, native index bytes, retrieval stages, generation stages and RSS use separate fields. p95 and p99 use nearest ranks. Native search and tokenizer samples have explicitly isolated timed boundaries. Profiles that reuse an identical generation request record this reuse. Fresh generation distributions exclude reused requests. Descriptors pin all model bytes used, and sequential acquisition preserved 2 GiB of disk headroom. NLI remains in the inherited inventory and this benchmark did not need to download it.

The inherited production defaults, release blockers and historical evidence remain as recorded by earlier Parts.

## Reproduction and review

Use the repository’s existing CPU environment and approved snapshots. The benchmark launcher lives in the repository and requires no public endpoint.

```bash
python scripts/benchmark_part_10.py validate --dataset data/evaluation/part-10
python scripts/benchmark_part_10.py infer --dataset data/evaluation/part-10 \
  --config configs/benchmark-part-10-development.yaml --split development --phase retrieval \
  --profiles A A4 B C D D-balanced D-dense D-shallow D-token D-parent --out /tmp/rag-part10/dev
python scripts/report_part_10.py --dataset data/evaluation/part-10 --split development \
  --results /tmp/rag-part10/dev --out /tmp/rag-part10/dev-report
```

Run B-qwen in its own inference process. Run E in a process dedicated to reranking. Historical and selected generation profiles go first on the locked split. Use the implementation commit in `evidence/benchmark/final-freeze.json` and its exact config. Use an empty output directory for a fresh reproduction. The result header binds the split, phase, model, config and permit. On infrastructure interruption, pass `--resume` with that identity to append only missing questions. Preserve any interrupted trailing bytes and all completed outcomes. Run the reporter against the result directory after inference.

For independent assessment, copy each review CSV before editing it. Review the expected obligation, role, date, unit, negation and exceptions against the actual frozen source and version. Record approval, correction, rejection or need for adjudication, optionally a reviewer role, the date and a factual explanation. Reviewers should work independently before adjudication. Agreement can be reported only if independently recorded. Keep corrected labels under a new dataset version and preserve this evaluation.

## Research sources

Ranked retrieval evaluation and relevance judgments follow standard IR practice with evidence-level adaptations. [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/), [NIST trec_eval](https://github.com/usnistgov/trec_eval), [BEIR](https://arxiv.org/abs/2104.08663)

Weighted rank fusion builds on the RRF rank contribution. Native similarity search uses the FAISS flat inner-product index. [Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114), [FAISS](https://github.com/facebookresearch/faiss)

Retrieval coverage and answer grounding are measured separately, with a further distinction for context delivery. [RAGAS](https://arxiv.org/abs/2309.15217), [Sufficient Context](https://arxiv.org/abs/2411.06037)

Model identities and intended modes are documented by their publishers. [Turkish BERT](https://huggingface.co/dbmdz/bert-base-turkish-cased), [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), [BGE reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3), [mDeBERTa NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli), [Qwen3 generator](https://huggingface.co/Qwen/Qwen3-0.6B)

## Locked run details

Keep a copy of the final freeze record before checking out the commit it identifies. The final branch includes both this record and the results. An isolated checkout at the implementation commit avoids changing an active development branch. Pass the copied record with `--freeze` on every locked command. Preserve the same model root and explicit benchmark configuration.

Run generation for profiles A, D-shallow, B, C and D in that order. Run the A, A4, B, C, D and D-shallow retrieval comparison in a BERT process. Run E retrieval separately and preserve its observed candidate score records. The single-profile E generation command accepts `--rerank-reuse /path/to/locked-test-retrieval-E.jsonl` for those exact records. The replay binds the dataset, freeze, profile, model descriptor, query and ordered candidate bytes. Fresh BGE CPU latency comes from the separate retrieval run. Execute B-qwen retrieval in a separate Qwen process. The reporter evaluates all collected cases against the locked scoring labels.

The launcher releases clean cached weight pages for unloaded Qwen embedding and BGE files before a generator-only launch. This recovers memory headroom after sequential experiments while the existing mandatory worker admission check continues to run. A reused index reports its original serialized byte count and explicitly marks its build time as unavailable for that session. The benchmark can reproduce document bytes using ReportLab 4.5.1 and the exact reviewed DejaVu Sans TrueType font identified in the dataset manifest. Committed fixture bytes support normal benchmark execution without the authoring tool.
