# Embedding provider evaluation

## Candidate research

Official model cards, repository revisions and artifacts were reviewed on 2026-12-01. Revision and pooling used in the original academic BERT notebook remain UNKNOWN. The table describes current reviewed candidate artifacts.

| Candidate | Reviewed revision | License | Dimensions / maximum documented context | Reviewed weights | CPU evaluation plan |
|---|---|---|---|---|---|
| dbmdz/bert-base-turkish-cased | b6e1de16c983e0f2c70664591ea3f22810072608 | MIT | 768 / 512 positions | 445 MB safetensors | Turkish cased encoder. Proposed attention-mask mean pooling and L2 normalization for a new comparison. Same document and query encoding. This is not a historical BERT sentence embedding reproduction. |
| BAAI/bge-m3 | 5617a9f61b028005a4858fdac845db406aefb181 | MIT | 1024 / 8192 tokens | 2.27 GB PyTorch binary identified, not an approved load format | Multilingual. Official pooling configuration uses CLS. Dense mode with L2 is the relevant path. Sparse and multi-vector capabilities do not replace the verified BM25. An official ONNX artifact exists, but safe staging and supported runtime are unresolved. |
| Qwen/Qwen3-Embedding-0.6B | 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 | Apache-2.0 | 1024 / 32768 tokens | 1.19 GB safetensors, 595,776,512 parameters | Multilingual. Last non-padding token, L2, a task instruction applied to queries, plain documents. The card identifies Transformers 4.51 or later support. |

The measured model parameter count for the other candidates was not obtained. Listed weight sizes are published artifact sizes, not downloaded byte totals, RAM use or measured CPU speed. MIT generally requires retaining copyright and license notices. Apache-2.0 has license and notice requirements, plus terms for modified redistribution. Review actual accompanying notices before redistribution. Model license and document rights are separate.

Start with one model, CPU, batch size one and at most 512 total model tokens, including instructions and special tokens. BERT has the smallest reviewed weight file and is the first practical smoke candidate if packages become available. Qwen is the next locally staged safetensors candidate. This ordering is based on resource and format posture, not measured retrieval quality. Available GPU memory is not required. Runtime RAM, speed, load time and inference throughput for all candidates are unmeasured. Allow at most 3 GiB of verified model snapshot content in one run. No concurrent model loads, training or generation were performed.

## Provider contract

The hash test double retains 128-dimensional deterministic lexical token hashing and L2-or-zero normalization. The provider exposes separate batch document and query operations and complete model, revision, tokenizer, instruction, pooling, normalization and device metadata. Empty text returns a zero vector. Invalid shape, nonfinite values and incompatible normalization are rejected. There is no real dependency import during package import.

The optional CPU loader supports the reviewed BERT and Qwen snapshots after explicit CLI opt-in and locally reviewed file hashes. It admits only a small allowlist of configuration and tokenizer files and the pinned safetensors artifact. The loader forbids remote code, network fallback and credentials, uses eval and inference mode, and refuses inputs that exceed the cap. Set the descriptor's Qwen query instruction to the documented Instruct/Query form. For model-to-model comparison use identical source chunks and test conditions. Only select the model-tokenizer flag for a separate tokenization experiment.

No verified local snapshot or embedding runtime was available. Actual inference and model ranking comparisons are BLOCKED. The measured development comparison uses only the deterministic test provider. No model weights were acquired. The recorded candidate revisions and artifact hashes are in [model inventory](../evidence/indexing/embedding-model-inventory.json).

## Research references

- [Turkish BERT model card](https://huggingface.co/dbmdz/bert-base-turkish-cased), [reviewed revision](https://huggingface.co/dbmdz/bert-base-turkish-cased/commit/b6e1de16c983e0f2c70664591ea3f22810072608) and [weight metadata](https://huggingface.co/dbmdz/bert-base-turkish-cased/blob/main/model.safetensors)
- [BGE-M3 card](https://huggingface.co/BAAI/bge-m3), [pinned pooling config](https://huggingface.co/BAAI/bge-m3/raw/5617a9f61b028005a4858fdac845db406aefb181/1_Pooling/config.json) and [artifact metadata](https://huggingface.co/BAAI/bge-m3/blob/5617a9f61b028005a4858fdac845db406aefb181/pytorch_model.bin)
- [Qwen3 Embedding card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and [pinned weight metadata](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/model.safetensors)

## Part 06.5 CPU runtime

The isolated Linux CPU profile installed Torch 2.15.0+cpu, Transformers 5.25.0, Tokenizers 0.23.3 and Safetensors 0.8.0 with verified wheel hashes. The platform proxy rejected the official Hugging Face API with HTTP 403 at CONNECT. The recorded BERT and Qwen safetensors remain the first two candidates for identical article chunks; BGE-M3's reviewed pickle weight remains excluded. Confirm identity, exact byte count and SHA-256 at the pinned revision after access is granted. I03 remains BLOCKED. A local tensor or tokenizer smoke check measures runtime availability only. [Runtime evidence](../evidence/remediation/embedding-runtime-validation.json)

## Part 06.6 access recheck

The verified CPU package profile was reinstalled from the three Linux hash locks and passed `pip check`. A limited pinned BERT metadata request was attempted once in the sandbox and once through the approved outside-sandbox path. Both failed before origin HTTP with `CONNECT tunnel failed, response 403`; direct address lookup returned no address. Artifact, redirect, and CDN checks therefore could not start, and repeated requests stopped. No weights or cache files were downloaded. A Torch normalization and Safetensors round-trip smoke passed, but no tokenizer or pretrained forward executed. I03 remains BLOCKED with zero actual models. [Part 06.6 access evidence](../evidence/remediation-06-6/model-access-verification.json)

## Part 06.8

PART 06.8 uses the frozen 7-document, 17-chunk development corpus for matched Hash, BERT and Qwen ranking and span delivery. See [embedding comparison](../evidence/remediation-06-8/embedding-comparison.json) and [actual-tokenizer comparison](../evidence/remediation-06-8/tokenizer-chunking-comparison.json).
