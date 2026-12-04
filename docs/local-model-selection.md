# CPU generation model selection

Qwen3-0.6B is the single acquired and executed generation candidate. The official model card advertises 32,768 context tokens and multilingual chat with an explicit non-thinking switch. The actual evaluation measures Turkish on the pinned model with 2,048 total tokens. The companion tokenizer and chat template come from the same pinned revision. The exact revision is `c1899de289a04d12100db370d81485cdf75e47ca`. The verified Safetensors snapshot contains 1,514,733,679 bytes. [Official Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/README.md)

| Candidate | Verified artifact information | Experiment |
|---|---|---|
| Qwen3-0.6B | Safetensors, Apache-2.0, loaded with the existing Transformers CPU lock | Actual Turkish pilot and end-to-end evaluations |
| Qwen2.5-1.5B-Instruct-GGUF | Official Q4_K_M, 1,117,320,736 bytes, Apache-2.0 metadata | Separate reviewed runtime needed. No acquisition or runtime measurement |
| Qwen3-1.7B | Official dense shards total 4,063,515,592 bytes before tokenizer data, Apache-2.0 | Exceeds the 2 GiB per-model authorization |

The 14-case pilot produced correct, supported answers on seven of ten adjudicated answerable items and abstained on all four negatives. The eight generation calls returned valid JSON. Median generation latency was approximately 2.74 seconds. Observed failures included application-side calendar handling and incomplete multi-part proposals. These findings supported keeping the existing CPU runtime and improving the application path. A cross-model quality ranking cannot be inferred. [Model selection record](../evidence/generation/model-selection.json) · [Pinned inventory](../evidence/generation/model-candidate-inventory.json)

## Historical DeepSeek

The sanitized notebook recovery recorded `deepseek-ai/deepseek-llm-7b-chat`, a historical CUDA path requesting four-bit loading, FP16 compute and automatic device mapping. Generation requested 150 new tokens, greedy decoding and a passed temperature of 0.3. The historical revision, CPU dtype, effective context, runtime and dependency compatibility remain unknown.

The pinned official upstream config identifies `LlamaForCausalLM` and 4,096 positions. The dense upstream shards total 13.82 GB and are published in PyTorch binary format. The weights carry separate DeepSeek Model License terms. Estimated four-bit weight storage alone is roughly 3.3 GiB, with additional runtime, metadata and KV cache memory. The historical bitsandbytes CUDA configuration does not establish a fit on the recorded 4 GiB laptop GPU or a compatible CPU path. No 7B payload or DeepSeek runtime was used. [Historical audit](../evidence/generation/historical-deepseek-audit.json) · [Official model card](https://huggingface.co/deepseek-ai/deepseek-llm-7b-chat/blob/afbda8b347ec881666061fa67447046fc5164ec8/README.md)
