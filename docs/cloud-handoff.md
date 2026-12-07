# Codex Cloud handoff — PART 01–06.6

> Historical development record for version `0.5.3.dev0`; the branch and acceptance status below describe that checkpoint, not the current release. For current installation and validation, see [installation](installation.md) and [final delivery](final-delivery.md).

## Identity and boundary

Current development version `0.5.3.dev0`. Repository: `ArtiesXRyuu/turkish-regulations-rag`. PART 06.7 branch: `part-06.7-model-validation`, based on merged PART 06.6 main commit `9885b898df5f84ce7cee8abfcc9c3918c56ab9f1`. Objective: grounded Turkish question answering for Kırıkkale University regulations and administrative documents. The university-era Colab notebook is historical evidence. The independent modernized package is a CPU-first, synthetic-verified Python RAG research baseline. No real document is approved for default indexing.

Start with [AGENTS](../AGENTS.md), [roadmap](../ROADMAP.md), [README](../README.md), [Cloud setup](cloud-environment-setup.md), the [sanitized audit](handoff/stage-02-summary.md) and the [technical plan](handoff/technical-plan.md). PART 06.5 is merged. PART 06.6 is locally complete to the extent allowed by Cloud policy. PART 07 has not started and remains blocked.

## Stage records

| Part | Objective and verified work | Status and open items |
|---|---|---|
| 01 | Source protection. 953 source files matched. Six selected backup copies matched. Three inert notebook cells were transferred locally. See [provenance](source-provenance.md) and [security](security-clearance.md). | Accepted. S01–S08 passed with stated backup scope. Physical backup independence and token revocation remain unverified. |
| 02 | Notebook recovery. Python packaging, NFKC, article chunking, validated records, safe UTF-8 fixture paths, CLI, CPU-only config. Ten local tests passed. See [recovery map](recovery-map.md). | Accepted. R01–R03 passed in the local offline wheel profile. Normal PyPI access was blocked. |
| 03 | Baseline RAG. Five fictional documents and 14 chunks, synchronized BM25 and hash dense results, RRF, source validation, extractive test double. 20 passed, two native FAISS tests skipped. See [baseline](baseline-pipeline.md). | Conditional. B01 and B03 PASS, B02 BLOCKED. |
| 04 | Advanced ingestion. 17 fictional records, PDF/DOCX/XLSX exercised with bundled Windows parsers, version conflicts, local policy and safe acquisition protocol verified with test transport. 34 passed, two skipped. See [ingestion](document-ingestion.md). | Accepted. D01–D03 PASS. Normal parser install, live acquisition, OCR, real corpus rights and full parser isolation remain open. |
| 05 | Chunk and index lifecycle. Seven synthetic sources and 34 Turkish questions; stable source spans, parent-child records, cache, pre-ranking filters and deterministic rebuild. 46 passed, two skipped. See [index architecture](vector-index-architecture.md). | Conditional. Synthetic I01 PASS, I02 PASS, I03 BLOCKED. Actual FAISS and actual embedding inference unavailable. |
| 06 | Turkish query analysis, independent rankers, RRF provenance, optional reranker and comparable synthetic ablation. 58 passed, two skipped. See [ablation](retrieval-ablation.md). | Conditional progression. H01 BLOCKED, H02 PASS for synthetic profiles, H03 PASS. Default expansion and reranking stay disabled. |

The historical Part 06 record is **60 selected, 58 PASS, 0 FAIL, 2 SKIPPED**. Historical integrity covered **953 source files and three snapshots**. The historical secret scan covered **136 text files**. These are desktop evidence, not a Cloud run. See [recorded tests](../evidence/retrieval/test-summary.json) and [security verification](../evidence/retrieval/security-verification.json).

## Model and retrieval decisions

The original encoder was `dbmdz/bert-base-turkish-cased`. Historical pooling, normalization and exact revision are unknown. [Embedding evaluation](embedding-model-evaluation.md) records the reviewed BERT, BGE-M3 and Qwen3-Embedding-0.6B revisions and licenses. [Reranker evaluation](reranker-evaluation.md) records the pinned BGE and Qwen reranker candidates and comparison policy. Actual pretrained model performance remains unmeasured.

The supported baseline uses 500/50 article chunks, a 128-dimensional deterministic hash test embedding and Python dot-product test backend. BM25 is an actual implementation (k1=1.2, b=0.75). Dense and sparse request four candidates each. Weighted RRF uses 0.7/0.3 and c=60. The native FAISS adapter uses IndexFlatIP and remains blocked. Default context is up to eight chunks and 4,000 characters. Expansion lowered Recall@4 on the small frozen set, so it stays disabled. Reranking is optional and disabled because the pretrained quality, latency and RAM gate is unmeasured.

## Prioritized open work for Part 06.5

1. Resolve the Windows PyPI DNS 11001 blocker by using approved Cloud connectivity and an isolated CPython 3.12 environment. Resolve and record actual Linux package artifacts. Verify independent parser installation.
2. Run actual FAISS and native CLI checks with the verified BM25 path. Close B02 only with genuine evidence.
3. Compare approved pretrained embedding candidates on identical conditions. Close I03 only after competent measurements.
4. Run a genuine CPU pretrained reranker experiment and evaluate H01 against its matched control. Measure latency and resource cost before any default change. Native hard-timeout isolation remains unverified.
5. Reduce false abstention with safe evidence validation. Historical default hybrid false abstention was **22/30 (73.3%)** and delivered evidence recall **0.267**. Four unsupported questions abstained. Retain independent evaluation for Part 10.
6. Rerun regressions and record Linux results. Actual DeepSeek/LLM inference, actual OCR and live downloader remain NOT RUN. Do not expand into Part 07 within Part 06.5.
7. Keep real corpus rights, current effective status, institution/source provenance and privacy unresolved until reviewed. Historical Hugging Face token revocation is unverified. Never reuse that credential.

Continue CPU-first. No training, fine-tuning, LoRA, QLoRA, mandatory GPU, untrusted pickle/native index loading or model-supplied executable code. Use pinned safe model artifacts and explicit authorization for external access. Complete each authorized Part as one comprehensive assignment. Technical artifacts are English and user-facing reports Turkish.

## Part 06.7 Cloud handoff

The official model metadata endpoint is reachable. The reviewed BERT, Qwen embedding and BGE reranker revisions and safetensors hashes were reverified, and the locked CPU runtime is installed. Actual artifact downloads redirect to `us.aws.cdn.hf.co`; a draft adds only that observed domain alongside `huggingface.co`, but the running environment still exposes only the apex domain. No weights or pretrained inference ran, so I03 and H01 remain open.

Span-v3 fixes the known PART 06.6 control to 19/19 with 7/7 safe abstentions and preserves development 28/30 plus 4/4. The fresh frozen control delivers 9/26 exact spans and safely abstains on 10/10 unsafe scenarios. This fails the 80% generalization target. PART 07 remains blocked by both actual-model evidence and fresh-control quality.

## Part 06.5 Linux handoff

Work based on the migration snapshot ref `f9f0abaa06f3b5bde34cf4cdd7c79b14f5b5f64f` is recorded at development version `0.5.1.dev0`. B02 passed with native Linux FAISS, filtered BM25 synchronization and manifest rebuild checks. I03 and H01 remain blocked by current model-host egress. The opt-in evidence profile passed the synthetic development targets and an additional frozen synthetic control evaluation. PART 07 is BLOCKED pending actual pretrained comparisons. See [runtime remediation](runtime-remediation.md) and the [acceptance matrix](../evidence/remediation/acceptance-matrix.json). The records in earlier sections describe the original migration snapshot.

## Part 06.6 Cloud handoff

The reusable Linux environment passed all 69 tests and native FAISS checks. The active task network policy reports no allowed hosts, and both controlled attempts to access pinned official Hugging Face metadata failed at proxy CONNECT with HTTP 403. No model, cache, credential, or unsafe artifact was used. I03 and H01 therefore remain BLOCKED.

The opt-in `configs/retrieval-part-06-6.yaml` profile uses native FAISS, actual BM25, hash test embeddings, controlled query variants, 0.3/0.7 RRF, and span-v2. It meets the development objective but not the new-control generalization aim. Do not promote it to a production legal evidence system. The next authorized task should first publish an effective Cloud allowlist, recheck one pinned metadata endpoint, record actual redirects, then execute sequential BERT/Qwen embedding and one reranker comparison. Do not begin PART 07 until I03 and H01 close and the control-set evidence gap is reviewed. [PART 06.6 acceptance](../evidence/remediation-06-6/acceptance-matrix.json)

## Part 06.8

PART 06.8 continued in private PR #4 on `part-06.7-model-validation` and integrated the owner-approved license changes from main. See the [acceptance matrix](../evidence/remediation-06-8/acceptance-matrix.json) and [model acquisition](model-acquisition.md).

## PART 07 checkpoint

The `part-07-grounded-generation` branch starts from merged PART 06.8 and adds the optional local answer command. See [verified acquisition](model-acquisition.md#part-07-generation-snapshot), [evaluation commands](grounded-generation.md), and the [PART 07 acceptance matrix](../evidence/generation/acceptance-matrix.json). The historical token revocation remains unverified.

## PART 08 checkpoint

The `part-08-gradio-operational-security` branch builds on merged PART 07. Reuse the verified local BERT and Qwen3 snapshots. Follow the [local UI quickstart](local-ui-quickstart.md) and validate through the loopback HTTP and browser commands. The current project uses the approved synthetic corpus.

## PART 09 checkpoint

PART 09 adds the locked Pytest runner, security checks, optional kernel worker network denial and evidence. Start with [testing strategy](testing-strategy.md), [reproducible installation](reproducible-installation.md) and the [release gate](security-release-gate.md).
