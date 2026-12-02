# Optional CPU reranking

## Research and planned runtime

Reviewed 2026-12-01. The published model files were inspected through metadata only.

- BAAI/bge-reranker-v2-m3, revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e, Apache-2.0, multilingual. The safetensors file is reported as 2.27 GB. The model takes a query/passage pair and returns a relevance logit. Optional sigmoid is monotonic and does not change rank. The project cap is 512 input tokens per pair. A publisher hard context limit and exact parameter count were not independently verified. [Official model card](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [Weight metadata](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/main/model.safetensors)
- Qwen/Qwen3-Reranker-0.6B, revision e61197ed45024b0ed8a2d74b80b4d909f1255473, Apache-2.0, multilingual. The published safetensors file is 1.19 GB with 595,776,512 parameters in repository metadata. The series lists 32K context, with an 8,192-token example. The official input requires an instruction/query/document prompt and model-specific prefix/suffix. Ranking derives from the relative yes/no logits, not free-form generation or the BGE classifier score. Qwen execution is deferred. [Official model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) · [Repository metadata](https://huggingface.co/api/models/Qwen/Qwen3-Reranker-0.6B)

The optional BGE adapter only accepts a vetted local descriptor and a pinned safetensors snapshot. It checks declared content hashes, maximum 3 GiB of snapshot files, at least 3 GiB available disk and 8 GiB available physical RAM before import or model load. It requires Torch and Transformers, CPU eval and inference mode, one pair per batch, explicit token limits and no network or credentials. Timeout checks are cooperative between pairs and after scoring. They cannot interrupt a native forward pass mid-call. A missing or invalid adapter leaves fusion order intact and reports fallback. No actual loading or inference ran, so direct RAM cost and latency are unmeasured.

The modes DISABLED, TEST_DOUBLE and PRETRAINED_MODEL stay distinct. TEST_DOUBLE scores unique query terms in a passage and verifies ranking mechanics. It provides no evidence about pretrained ranking quality. For a future explicitly authorized CPU run, use a pinned local descriptor passed with --reranker-descriptor. The descriptor contains model, revision and files with SHA-256 digests. Place it in the ignored .rag-models directory beside a directory named by the descriptor SHA-256 plus -snapshot. The default remains DISABLED.

## Gain/cost policy

The policy was recorded in local configuration before measurements. Compare actual reranking against the same hybrid pool20 profile with reranking disabled. Initial decision limits are at least +0.03 MRR@4 and +0.03 nDCG@4, at most 0.02 Recall@4 loss, at most +500 ms median query delay, and at most +3,072 MiB incremental peak RAM. The limits are pragmatic for a CPU-first interactive prototype and a 30-question development set. They are not production service objectives. An actual comparison with missing RAM or failures cannot select a default. No measured real gain was established.

## Part 06.5 status

The verified Linux CPU dependencies are available in the optional profile. The Hugging Face proxy denial blocked the pinned BGE snapshot. No pretrained reranker scores, model load time, incremental RAM or latency were obtained. The model-free ablation retains the lexical test double as a mechanics check. H01 remains BLOCKED and the default remains DISABLED. After access is granted, stage the pinned BGE safetensors, hold the hybrid candidate pool and embedding provider fixed, and apply the recorded gain and cost policy. Test cooperative timeouts separately from any future native hard timeout.

## Part 06.6 status

The active Cloud task still has no effective Hugging Face allowlist. The controlled metadata request was denied by the proxy before official model metadata, so no reviewed local reranker snapshot exists. No forward pass, pair formatting, model score, native timeout, latency, or RAM measurement was performed. Existing lexical and unavailable-model tests remain mechanics evidence only and are not represented as pretrained results. H01 remains BLOCKED and reranking remains disabled by default. [Runtime record](../evidence/remediation-06-6/reranker-runtime-validation.json)

## Part 06.8

PART 06.8 uses the same hybrid candidate IDs and cutoff for matched BGE CPU evaluation. See [paired gain and cost measurements](../evidence/remediation-06-8/reranker-runtime-validation.json). The older 8 GiB free-memory and 3 GiB free-disk estimates were replaced with a cgroup-aware 5 GiB and 1 GiB preflight for loading an already acquired snapshot.
