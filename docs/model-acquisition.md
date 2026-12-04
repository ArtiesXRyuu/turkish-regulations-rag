# Verified local CPU model acquisition

The acquisition helper is a standard-library script. It uses the active Cloud proxy and system CA trust. It accepts HTTPS redirects only to the pinned Hugging Face and official storage hostnames. It checks every file against its reviewed size and SHA-256. Range requests must match the exact published byte intervals, then pass a SHA-256 check over the complete file. The script emits one JSON record per model, including attempted bytes and destination hostnames.

A staged snapshot is published before its descriptor. Existing descriptors and complete snapshots are validated against the pinned inventory before reuse. Invalid or incomplete snapshots fail closed. Acquisition is limited to 3 GiB for one model and 6 GiB per invocation. When dividing an experiment across invocations, account for the aggregate run including partial transfers. All weights and descriptors reside in the ignored `.rag-models` directory.

```sh
timeout 960 .venv/bin/python -B scripts/acquire_part_06_7_models.py \
  bert qwen bge-reranker nli --workers 8 --seconds 910
```

This is the supported single-invocation form. Adjust the deadline within the helper's bounds for a slower connection. The recorded Cloud run used separate bounded transfers and the same snapshots. The verified model inventory is recorded in [model artifacts](../evidence/remediation-06-8/model-artifact-manifest.json). The Cloud status tool verified that the latest published configuration was effective. The actual API and CDN requests established HTTPS behavior for this run. See [network observations](../evidence/remediation-06-8/network-policy.json).

Model inference loads verified local data with `local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True` and `token=False`. The CPU profile uses FP32 for Qwen and mDeBERTa on the measured AVX2 machine and limits model inputs to 512 tokens. The real models are optional. No source corpus or query content is sent to Hugging Face.

Turkish BERT and mDeBERTa carry MIT metadata, while Qwen and BGE carry Apache-2.0 metadata. Model terms, upstream attribution and the project's [license scope](../LICENSE-SCOPE.md) apply independently. No model files or third-party license rights are redistributed by this change.

[Hugging Face downloads](https://huggingface.co/docs/hub/en/models-downloading) · [Xet storage](https://huggingface.co/docs/hub/xet/using-xet-storage)

## Reproduce the PART 06.8 evidence

Run from the repository root after setup. Each command is a separate CPU process. The final control command uses the frozen manifest and must be treated as an evaluation, not a calibration step.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
timeout 120 .venv/bin/python -B scripts/evaluate_part_06_8_models.py hash
timeout 120 .venv/bin/python -B scripts/evaluate_part_06_8_models.py bert --chunking
timeout 75 .venv/bin/python -B scripts/evaluate_part_06_8_models.py bert --native-only
timeout 160 .venv/bin/python -B scripts/evaluate_part_06_8_models.py qwen
timeout 240 .venv/bin/python -B scripts/evaluate_part_06_8_models.py bert --reranking --evidence-ablation
timeout 180 .venv/bin/python -B scripts/evaluate_part_06_8_evidence.py --model bert --with-nli
timeout 125 .venv/bin/python -B scripts/evaluate_part_06_8_evidence.py --fresh
.venv/bin/python -I -B -m unittest discover -s tests/unit
.venv/bin/python -I -B -m unittest discover -s tests/integration
.venv/bin/python -I -B -m unittest discover -s tests/model_runtime
```

The BGE comparison uses four results per retrieval leg and at most eight reranker pairs. Use `--rerank-leg 17` to reproduce the initial wide-pool diagnostic. The NLI and reranking ablation reuses scores for identical ordered candidate pools. Model-free tests require no model files. Run the separate local model tests only after acquisition. Output is synthetic and includes no model or embedding cache data.

## PART 07 generation snapshot

Use the existing CPython 3.12 CPU environment and hash-locked optional dependencies. On a fresh environment install only the applicable locked groups. The selection uses the existing Transformers runtime, with no extra Python dependency or quantization library.

```sh
.venv/bin/python -m pip --isolated install --only-binary=:all: --require-hashes \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
  -r requirements-model-cpu-linux.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pip check
timeout 510 .venv/bin/python -B scripts/acquire_part_07_model.py --seconds 480 --workers 6
# Acquire Turkish BERT only if its verified snapshot is absent.
timeout 360 .venv/bin/python -B scripts/acquire_part_06_7_models.py bert --seconds 330 --workers 6
```

Generation acquisition verifies official HTTPS redirects, reviewed exact lengths and SHA-256 hashes. The helper enforces the 2 GiB snapshot and 3 GiB invocation ceilings and reserves 2 GiB free disk. Current policy enables a single allowlisted generation candidate. The worker rechecks the exact descriptor and all artifact digests on load. Keep these files inside the ignored `.rag-models` directory. Model weights and corpus material are governed separately from repository code. See [verified artifact inventory](../evidence/generation/model-artifact-manifest.json).
