# Frozen corpus retrieval ablation

The same 7 approved synthetic documents, 17 article 500/50 chunks and 34 questions from Part 05 are used for every profile. Evidence records the SHA-256 values of configuration and question set. Thirty questions contribute ranking metrics. Four unsupported or insufficient questions contribute separate abstention counts. The corpus, authored labels and earlier comparison evidence are unchanged.

Primary comparisons are dense, BM25 and hybrid on the same baseline settings. The fourth primary profile, hybrid plus actual pretrained reranking, is BLOCKED. The lexical reranker is a separate functional comparison against hybrid pool20. Additional runs change original/normalized/expanded query, RRF weights, constant (20/60/100), candidate requests (4/8/20/50) or final limits (4/6/8) individually. The 20 and 50 requests are clipped to the 17 eligible records before observable candidate counts. BM25 can return fewer results because unmatched rows are excluded. The benchmark preserves the default configuration.

Recall counts unique labelled target spans fully contained by selected chunks. MRR is the first relevant reciprocal rank. nDCG discounts a binary gain for each chunk that first introduces an uncovered target. Hit rate and complete multisource coverage are separate. Candidate Recall@10 is measured before and after reranking. Final Recall@K values at 1, 3, 4, 5 and 8 refer to the ranked and budgeted selection before the evidence gate. Delivered evidence recall and false abstention are separate. This guards against conflating retrieval ranking with answerability.

Latency uses perf_counter in one process and a shared, prebuilt index. Each profile has one first query and 33 remaining queries. The latter report median, nearest-rank p95, minimum and maximum. Dense timing includes query encoding and search. Query analysis, filtering, sparse search, fusion, reranking and selection are timed separately. This is a small CPU experiment, not a calibrated production latency baseline. The first query per profile is not a fresh process or model startup. Model loading and real reranker RAM were not measured. Part 10 requires independent data.

[Measured runs](../evidence/retrieval/retrieval-ablation.json) · [Latency results](../evidence/retrieval/latency-results.json)

## Observations from the executed profiles

BM25 Recall@4 was 0.867 versus 0.817 for both dense and default hybrid. The sparse-weighted hybrid experiment reached 0.900 on this set. Equal weights also reached 0.900. Switching c to 20 or 100 left the measured ranking metrics unchanged. Optional query expansion reduced Recall@4 from 0.817 to 0.783. It remains disabled. Requests of 20 and 50 both had an effective maximum of 17. At rank four, the eight-candidate-request comparison matched those larger profiles. No setting is promoted on this development set alone.

The lexical reranker test double added 0.058 MRR@4 and 0.044 nDCG@4 with no Recall@4 change against the matched pool20 control. It added around 0.225 ms to median total latency in this run. This is functional evidence only. The pretrained gain/cost gate is unmeasured.

Default hybrid abstained on all four unsupported questions and incorrectly abstained on 22 of 30 answerable questions. The first lexical rule incorrectly abstained on all 30. A more explicit request-word and suffix rule improved coverage while remaining conservative. This evidence gate is still too restrictive for production and is not a substitute for grounded answers. The fixed questions were not relabelled or edited.

## Part 06.5 Linux ablation

Native FAISS IndexFlatIP with the same 128-dimensional hash test vectors and real BM25 reproduced the Windows rank and abstention baseline. The matched span assessment experiment holds the ranked candidates fixed. Recall@4 is 0.817 and source span recall is 0.733 under the baseline ranking settings. In the exploratory native model-free ablation, 0.3/0.7 and 0.5/0.5 fusion both reached Recall@4 0.900. Sparse-weighted fusion yielded MRR@4 0.861. BM25 alone reached Recall@4 0.867 and MRR@4 0.850, with the same delivered span recall. Query expansion reduced Recall@4 to 0.783. These are measurements of hash-vector profiles on synthetic development questions. The saved remediation profile retains the matched ranking parameters. [Cloud ablation results](../evidence/remediation/retrieval-ablation.json)

## Part 06.6 bounded ablation

The actual-model legs remain explicitly BLOCKED; no test double substitutes for them. The model-free legs use native FAISS, the 128-dimensional hash provider, actual BM25, identical 500/50 chunks, filters, labels, and span-v2 gate. The selected separate profile uses controlled expansion, 0.3/0.7 weighted RRF, four candidates per leg, c=60, final eight, and query-derived document-type filtering. It reached Recall@4 1.000, MRR@4 0.919, nDCG@4 0.937, exact span recall 0.933, and 2/30 false abstentions. BM25 alone reached Recall@4 0.967 and span recall 0.900; hash dense alone reached 0.850 and 0.767. The selected profile kept the stronger safety/delivery result with lower cost than pool8. The historical global profile is unchanged; the new configuration remains opt-in.

The once-run new control separates ranking from evidence delivery. Ranking Recall@4 was 1.000, but exact span delivery was only 8/19. All seven unsupported, conflicting, wrong-article, or ineligible cases abstained. This result prevents a production-readiness claim and shows that development gains do not close general evidence understanding. [Part 06.6 ablation](../evidence/remediation-06-6/retrieval-ablation.json)

## Part 06.8

See the [PART 06.8 ablation records](../evidence/remediation-06-8/retrieval-ablation.json) for matched ranking weights, candidate limits and evidence policy comparisons. The final control ran with its separately frozen policy.
