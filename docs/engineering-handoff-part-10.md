# PART 10 engineering handoff for Google Antigravity

> Historical engineering handoff for PART 10, retained with its original environment and provenance details. For the current research prototype, see [final delivery](final-delivery.md) and [installation](installation.md).

## Baseline and custody

The private repository is `ArtiesXRyuu/turkish-regulations-rag`. The verified application baseline is `main` at `b7c5cba600998fbd32bb89715dc9795b8654400b`, tree `41311cf5d980423fb872b8dc499af1daad9a1a0c`, version `0.9.0.dev0`. It contains all 583 tracked files at the time of this handoff. PR #8 merged the PART 10 branch ending at `e47d366636f59bfc0e08e8aa18745d649ef4e8fb`. The locked inference commit was `8b1fbbbac41d400f8354667d9814e8737e8f8dac`. These three identifiers represent the merged application, the final evidence branch and the exact experimental implementation respectively. [PART 10 pull request](https://github.com/ArtiesXRyuu/turkish-regulations-rag/pull/8), [locked freeze](../evidence/benchmark/final-freeze.json)

PART 01–06 entered the remote repository through PR #1 as a migration checkpoint. PRs #2–8 preserve the following remediation and implementation stages. The pre-handoff Cloud checkout was clean, had no stash entries and had no branch commits missing from the fetched remote branches. The source tree has full Git history, no Git submodules and no tracked Git LFS pointers at the verified main commit. The original academic archive and historical raw materials were outside the transfer scope. Model artifacts, credentials, environments and generated indexes must stay outside Git. Keep the independent mirror and bundle outside the Antigravity working directory. [Transfer manifest](handoff/transfer-manifest.json), [license scope](../LICENSE-SCOPE.md)

## Purpose and historical notebook

This is a local Turkish university-regulation question-answering research prototype. Approved synthetic documents exercise provenance, effective dates, operator workflow and evidence-grounded answers. Any future use of real institutional documents depends on rights, privacy and release review.

The original notebook used PyPDFLoader, Docx2txtLoader and pandas Excel readers, then attempted encoding repair and NFKC normalization. It used recursive 500-character chunks with 50-character overlap and added source headings after splitting. Turkish BERT powered FAISS retrieval with a BM25 leg, each configured for four results. The ensemble used dense/sparse weights 0.7/0.3. The original generator was DeepSeek LLM 7B Chat with a CUDA 4-bit branch, an author-specified 150 generated tokens and a Turkish “Bilmiyorum” instruction for unsupported questions. Original package revisions, BERT pooling and normalization, FAISS metric, exact fusion behavior, effective context limit and generation runtime remain unverified. PART 10 reconstructed retrieval with explicit modern substitutes and ran the same local Qwen generator across matched profiles. [Original parameters](original-technical-parameters.md), [historical reconstruction](../evidence/benchmark/historical-baseline-reconstruction.json)

## Development record

| Part | Implementation and observed outcome |
| --- | --- |
| 01 | Cleared the sanitized working scope and protected the private academic material and exposed credentials. The historical token-revocation requirement remains open. |
| 02 | Recovered notebook structure and reviewed static cells. Mapped original architecture, dependencies, configuration and unknowns. |
| 03 | Built the offline synthetic CLI, approved corpus baseline, retrieval/generation interfaces and deterministic doubles. Native Linux FAISS was verified in B02. |
| 04 | Added approved PDF, DOCX, XLSX and TXT ingestion, strict document validation, normalization, structured locations and source version/effective-date controls. Windows fixture parser execution was recorded. |
| 05 | Added article, token and parent-child chunk strategies, checked embedding interfaces, source-offset-aware indexing and the native FAISS lifecycle. The matched BERT/Qwen embedding comparison passed I03. |
| 06 | Added BM25, weighted reciprocal rank fusion, source filters and optional BGE. H01 measured actual reranking. Added CPU latency kept reranking disabled by default. |
| 06.5 | Stabilized native FAISS and the first bounded span policy, with verified Linux setup. Model-dependent checks were blocked in that execution. |
| 06.6 | Refined structural support checks and measured 28/30 on development. The fresh-control acceptance failed. |
| 06.7 | Span-v3 reached 19/19 on a previously observed control and 9/26 on its original fresh control. The original R67-08 failure remains the independent result. |
| 06.8 | Recovered pinned model execution, measured wider reranking pools and assessed NLI. Structural controls delivered 25/30 development, 8/26 on the 06.7 control, and 31/40 on the fresh 06.8 control with 20/20 safe negative abstentions. The fresh coverage target failed. |
| 07 | Added local Qwen3 strict structured generation, source-bound citation and independent verification, including a conservative path and bounded candidate recovery. The fresh control achieved 23/24 supported answers, while historical controls produced 7/26 and 30/40. Those are distinct datasets. |
| 08 | Added a loopback Gradio interface with the shared answer service, validated citations, bounded queue, request middleware and local browser smoke checks. |
| 09 | Verified 121 deterministic and five pretrained regression contracts, Linux and Windows model-free CI and defensive boundaries. Accepted 36/38 scoped criteria conditionally. P09-21 and P09-27 remained blocked. |
| 10 | Froze a machine-authored synthetic benchmark, ran actual matched retrieval and generation comparisons, measured CPU and uncertainty, and preserved complete scoring traces. The selected profile improved retrieval coverage. Complete grounded answer delivery remains the principal quality problem. |

[Roadmap](../ROADMAP.md), [historical diagnostics](../evidence/benchmark/historical-root-cause.json), [PART 07 evidence](../evidence/generation/historical-quality-remediation.json), [PART 09 matrix](../evidence/testing-security/acceptance-matrix.json)

## Current runtime interfaces

| Stage | Implementation |
| --- | --- |
| Ingestion and registry | [ingestion.py](../src/rag_chatbot/ingestion.py), [document_parsers.py](../src/rag_chatbot/document_parsers.py) and [indexing_corpus.py](../src/rag_chatbot/indexing_corpus.py) establish approved source identity, normalized projection, document version, location, eligibility and effective date. |
| Chunking and indexing | [advanced_chunks.py](../src/rag_chatbot/advanced_chunks.py) preserves versioned source offsets. [embedding_providers.py](../src/rag_chatbot/embedding_providers.py) supplies deterministic doubles and reviewed pretrained encoders. [index_lifecycle.py](../src/rag_chatbot/index_lifecycle.py) builds native FAISS IndexFlatIP over normalized vectors and local BM25. |
| Ranking | [retrieval_engine.py](../src/rag_chatbot/retrieval_engine.py) filters approved candidates and selects bounded ranked evidence. [ranking.py](../src/rag_chatbot/ranking.py) provides weighted RRF. [reranking.py](../src/rag_chatbot/reranking.py) optionally applies BGE to a capped common pool. |
| Evidence and answer | [evidence_assessment.py](../src/rag_chatbot/evidence_assessment.py), [semantic_evidence.py](../src/rag_chatbot/semantic_evidence.py) and [grounded/pipeline.py](../src/rag_chatbot/grounded/pipeline.py) separate ranking, eligibility, support, context construction and final answers. The local Qwen worker emits structured evidence IDs through [local_model.py](../src/rag_chatbot/grounded/local_model.py). [claims.py](../src/rag_chatbot/grounded/claims.py) validates citation identity, version, offsets and original quoted bytes, then the pipeline independently validates claim support and abstains when required. |
| Application | [grounded/service.py](../src/rag_chatbot/grounded/service.py) implements `AnswerService`, shared by CLI and Gradio. [ui/](../src/rag_chatbot/ui/) contains presentation and request validation. `LocalBoundary` enforces loopback request limits and denies unnecessary routes. |
| Isolation and verification | [model_worker.py](../src/rag_chatbot/model_worker.py) manages bounded persistent workers. [worker_isolation.py](../src/rag_chatbot/worker_isolation.py) provides optional enforced Linux seccomp network denial. [tests/](../tests/) and the pinned [CI workflow](../.github/workflows/ci.yml) cover model-free Linux/Windows contracts and separately invoked actual Linux model contracts. |

## Approved pretrained inventory

| Model | Exact revision | Role | Upstream license |
| --- | --- | --- | --- |
| `dbmdz/bert-base-turkish-cased` | `b6e1de16c983e0f2c70664591ea3f22810072608` | Local Turkish dense embedding and D-shallow encoder | MIT |
| `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | Comparative dense embedding | Apache-2.0 |
| `BAAI/bge-reranker-v2-m3` | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | Optional ranking experiment | Apache-2.0 |
| `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` | Historical optional NLI signal | MIT |
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Local structured generation | Apache-2.0 |

Default operation does not enable all five models. Real local generation opts into BERT, native FAISS and Qwen3. BGE and NLI are optional research components. PART 09 verified all five pretrained contracts. PART 10 reran the four models used in its experiments and retained PART 09 NLI evidence. Acquire reviewed snapshots only when needed. The helpers and loaders verify canonical descriptors and exact size/SHA-256 inventories, enforce safetensors and prevent model-supplied code. [Current model manifest](../evidence/benchmark/model-artifact-manifest.json), [PART 09 model verification](../evidence/testing-security/actual-model-regression.json), [acquisition policy](model-acquisition.md)

## Locked benchmark results

PART 10 used 34 synthetic documents and 120 questions. Development and locked test each had 60 questions and separate source families. Eight locked retrieval profiles and six matched generation profiles completed. D-shallow is the selected research profile. It uses article-aware 500/50 character chunks, BERT, native FAISS, BM25 and weighted RRF with 0.3/0.7 weights and eight candidates per retrieval leg. Gold labels are read only by offline scoring. The corpus was machine checked. Independent annotation review is pending.

| Measure | Locked D-shallow |
| --- | --- |
| Macro Recall@10 | 97.5%. Historical A was 82.5%. The paired difference was +15.0 points with 95% bootstrap interval +5.0 to +27.5. |
| Complete evidence within top ten | 39/40 answerable questions, with 49/50 required units recovered |
| Complete evidence delivered to generation | 6/40 answerable questions |
| Complete correct grounded answer | 3/40 (7.5%). Each of the six generation profiles returned 3/40. |
| Appropriate abstention | 19/20 negatives, with 15/20 exact expected negative statuses |
| Abstention precision | 19/56 (33.9%). The 37 remaining deliberate abstentions were on answerable questions. |
| Published citation support | 3/3 (100%), with a Wilson 95% interval of about 43.9% to 100% |
| Unsupported published claims | 0/3 observed |
| End-to-end p50 / p95 | 217.2 ms / 4,860.2 ms on fresh requests |
| E compared with D | 60/60 matched pools. nDCG@10 went from 0.775 to 0.874; fresh BGE added 4,576.6 ms median. Complete correctness stayed at 3/40. |

The three published claims are too few to establish general citation-support or unsupported-claim rates. E01 is blocked by independent review. E02 passed the matched comparison. E03 met the provisional point thresholds. The measured answer correctness is low and the release gate remains blocked. [Locked results](../evidence/benchmark/locked-test/summary.json), [acceptance](../evidence/benchmark/acceptance-matrix.json), [full report](../evidence/benchmark/report.tr.md)

## Failure investigation boundaries

The selected locked profile reports 33 evidence-selection or context failures, four generation or factual-gate failures, one retrieval failure and four abstention-status failures. This classification locates observed stages. It does not assign an experimentally isolated cause to every case. `l-003` is a two-part example. The system reports `NO_RELEVANT_ELIGIBLE_UNITS` while the question asks for a responsible office and a deadline. In the selected profile no locked paraphrase or multi-evidence case was completely answered. [Failure CSV](../evidence/benchmark/locked-test/failures.csv), [raw selected-profile results](../evidence/benchmark/locked-test/runs/locked-test-generation-D-shallow.jsonl)

Start the trace in `GroundedQA.answer`. `semantic_evidence.requirements` splits compound requirements using bounded Turkish patterns. `evidence_assessment._forms`, `_request` and `_match` extract and compare lexical, structural and typed constraints. Those paths can be sensitive to Turkish morphology, paraphrase, actor vs. authority, condition markers and exception or cross-article scope. `_unit_sources` constructs source-bound units and retains required neighboring scope. `_compatible_with_question` and `_matches_part` determine bounded recovery and final support. Pool ordering, version/span deduplication, `max_units`, `max_documents`, and the provider token budget can affect which multi-source requirements arrive together. Approved citations and complete claims are separate checkpoints. `trace_context=True` records prompt source versions, spans and scope spans without adding gold to runtime input.

PART 06.5–06.8 and PART 07 made local and structural improvements but failed some held-out or historical generalization thresholds. The PART 06.8 mDeBERTa execution predicted entailment around 0.987 on a Turkish working-day versus calendar-day mismatch and confused another neutral pair with contradiction. NLI confidence alone cannot certify a legal qualifier. Preserve literal unit, version, actor, condition and exception checks and require independent evidence for any verifier change. [NLI validation](../evidence/remediation-06-8/nli-runtime-validation.json), [generation diagnostics](../evidence/generation/historical-quality-remediation.json)

## Security and release limits

OS-level filesystem confinement remains unverified (P09-21). Historical Hugging Face token revocation remains unverified (P09-27) and belongs to the account owner. Gradio CSP concessions require browser-policy review. The enforced Linux seccomp tests establish network denial for the explicitly configured worker scope. They do not establish OS filesystem confinement, Windows worker isolation or host-wide isolation. Independent benchmark review and real-document rights, privacy and redistribution review are pending. Keep the release and production gates blocked. [Release security record](../evidence/testing-security/release-security-gate.json), [runtime isolation](runtime-isolation.md), [operational security](operational-security.md)

## Reproduction and operation

Commands below are taken from the committed CLI, locks and previous runbooks. The custody operation did not install packages, acquire snapshots or rerun inference. The historical verification records specify the platforms and commands previously run.

```sh
# From the repository root on Linux, with CPython 3.12.
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements-build-locked.txt -r requirements-test.txt
.venv/bin/python -m pip --isolated install --no-deps --no-build-isolation --no-index .
.venv/bin/python -m pip check
.venv/bin/python -I -m pytest -m unit --require-optional

# Optional profiles, installed only for their intended runtime.
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements-documents-linux.txt -r requirements-vector-linux.txt
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --only-binary=:all: --require-hashes -r requirements-model-cpu-linux.txt
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements-ui-linux.txt
.venv/bin/python -m pip check

# Approved acquisition and integrity check. A complete local snapshot is
# rehashed by the same helper on reuse. Missing artifacts can be downloaded.
timeout 960 .venv/bin/python -B scripts/acquire_part_06_7_models.py bert qwen bge-reranker nli --workers 8 --seconds 910
timeout 510 .venv/bin/python -B scripts/acquire_part_07_model.py --seconds 480 --workers 6

# PART 10 used the first two model-free selections and the four-model selection.
.venv/bin/python -I -m pytest -m 'model_free and not os_isolation' --require-optional
.venv/bin/python -I -m pytest -m os_isolation --require-optional
.venv/bin/python -I -m pytest --actual-model tests/model_runtime -k 'not nli_entailment'
# With all five approved snapshots, use the repository's full model selection.
.venv/bin/python -I -m pytest --actual-model tests/model_runtime
.venv/bin/python -I scripts/check_repository_security.py --history

.venv/bin/python -m rag_chatbot --help
.venv/bin/python -m rag_chatbot retrieve --question 'Pirinç pul' --mode bm25
.venv/bin/python -m rag_chatbot serve --mode TEST_DOUBLE --allow-undated-fixtures
.venv/bin/python -m rag_chatbot serve --mode LOCAL_PRETRAINED --deny-worker-network --allow-undated-fixtures
```

Use CPython 3.12 with `py -3.12 -m venv .venv` and `.venv\Scripts\python.exe` on Windows. Apply the same build/test pins and the `requirements-documents-vector-windows.txt` optional lock. The hosted Windows profile runs `-m "unit and not linux"` and `-m "(integration or security) and not linux"` with `--require-optional`. Native pretrained generation and seccomp remain Linux profiles. [Installation](reproducible-installation.md), [testing](testing-strategy.md), [Gradio runbook](local-ui-quickstart.md)

```sh
.venv/bin/python scripts/benchmark_part_10.py validate --dataset data/evaluation/part-10
.venv/bin/python scripts/benchmark_part_10.py infer --dataset data/evaluation/part-10 --config configs/benchmark-part-10-development.yaml --split development --phase retrieval --profiles A A4 B C D D-balanced D-dense D-shallow D-token D-parent --out /tmp/rag-part10/dev
.venv/bin/python scripts/report_part_10.py --dataset data/evaluation/part-10 --split development --results /tmp/rag-part10/dev --out /tmp/rag-part10/dev-report
# Recompute committed locked scores from the preserved raw runs without models.
.venv/bin/python scripts/report_part_10.py --dataset data/evaluation/part-10 --split locked-test --results evidence/benchmark/locked-test/runs --out /tmp/rag-part10/locked-report
```

To reproduce locked inference, copy the freeze JSON outside the checkout before switching an isolated worktree to its `implementation_commit`. Run from that worktree with the same verified descriptors under the absolute model root. Set `RAG_BENCHMARK_PYTHON`, `RAG_MODEL_ROOT` and `RAG_FREEZE_FILE` to the existing interpreter, snapshot folder and copied freeze file. This reproduces the phase order recorded for PART 10.

```sh
run_locked() {
  "$RAG_BENCHMARK_PYTHON" scripts/benchmark_part_10.py infer \
    --dataset data/evaluation/part-10 --config configs/benchmark-part-10.yaml \
    --split locked-test --freeze "$RAG_FREEZE_FILE" --model-root "$RAG_MODEL_ROOT" \
    --out /tmp/rag-part10/locked "$@"
}
run_locked --phase generation --profiles A D-shallow B C D
run_locked --phase retrieval --profiles A A4 B C D D-shallow
run_locked --phase retrieval --profiles E
run_locked --phase generation --profiles E \
  --rerank-reuse /tmp/rag-part10/locked/locked-test-retrieval-E.jsonl
run_locked --phase retrieval --profiles B-qwen
```

Frozen code, dataset, configuration, artifacts and candidate identities must match. Use a fresh output directory to keep the original runs immutable. [Locked run instructions](benchmark-part-10.md#locked-run-details)

## Next investigation

Investigate how to deliver sufficient eligible evidence and correctly answer complex Turkish regulatory questions while preserving factual verification and safe abstention. First map one-source, paraphrase, authority, negation, exception and multi-source cases through rank, span, context, model decision and final verifier. Use those observations to explain whether the failure involves representation, policy, context or verification. Measure alternatives under a fresh evaluation protocol with independent review. Reserve previously observed frozen cases for diagnostics and regression, and preserve both benchmark versions and every original outcome. Keep Antigravity pointed at the verified working clone on `main` with the separate handoff branch available for reference.
