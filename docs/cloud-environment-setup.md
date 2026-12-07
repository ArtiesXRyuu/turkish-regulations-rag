# Cloud environment setup

> Historical migration setup instructions. The branch and environment requirements below describe the earlier cloud checkpoint. Use [installation](installation.md) for current setup.

The historical migration used repository `ArtiesXRyuu/turkish-regulations-rag` when private and branch `migration/part-06-cloud-handoff`. For reproduction, use the corresponding historical commit and an isolated environment that can access this repository and run CPython 3.12. Use the official PyPI index under the environment's network policy. CPU is sufficient for the model-free phase. No credential, live downloader, server or model download is part of setup.

From the repository root:

```sh
bash scripts/setup_cloud.sh
.venv/bin/python -m pip check
.venv/bin/python -I -B -m unittest discover -s tests/unit -v
.venv/bin/python -I -B -m unittest discover -s tests/integration -p test_pipeline.py -v
```

`PYTHON=python3.12` is the default and can be overridden with another compatible executable. The script uses the project's PEP 517 build configuration and `requirements-build.txt` documents the pinned build backend. On Windows, use `py -3.12 -m venv .venv` and the corresponding `.venv/Scripts/python.exe`. Existing Windows environments can still build a wheel with the trusted bundled tools as documented in [development-environment.md](development-environment.md).

## Explicit optional steps

- Document parsing. In a network-authorized environment, run `.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: -r requirements-documents.txt`, then `pip check`. Those versions were observed on bundled Windows Python. Linux wheel resolution and execution are unverified. If the list does not resolve, document incompatibilities and resolve the document extra within Part 06.5 before updating the pinned graph. Run all integration tests to verify the document, indexing and retrieval flows.
- Native vector retrieval. Resolve FAISS CPU and compatible NumPy from official wheels for the actual Cloud OS and architecture. Verify the artifacts, run `pip check`, and then run the two native tests and `build-index --backend faiss` and `build-vector-index --backend faiss`. The Windows artifact in the previous environment guide is evidence only and is not a Linux install target.
- Optional pretrained runtimes. Resolve and record the CPU dependencies independently under the recorded remediation scope. Stage vetted local model descriptors and pinned safe files only after authorization. Do not add optional runtimes to the core graph or download model weights in setup.
- Parser fixtures. The checked-in fictional binaries are ready to use. Regenerating them changes their bytes. On non-Windows hosts, set `RAG_FIXTURE_FONT` to a licensed local TrueType font if running the authoring script. Do not accidentally overwrite frozen evidence during a normal setup.

Historical tests and evidence are Windows results. The migrated package was verified in a relocated Windows checkout. Linux setup execution is NOT RUN. These statements refer to the original migration checkpoint; subsequent Part 06.5 verification is recorded below.

## Part 06.5 Linux verification

The earlier Windows record above is historical. Debian 13 x86_64 and CPython 3.12.14 passed the setup script and the full parser and FAISS suites. The Linux locks contain wheel hashes. Install the optional profiles after the core project from the repository root:

```sh
bash scripts/setup_cloud.sh
.venv/bin/python -m pip --isolated --disable-pip-version-check install \
  --index-url https://pypi.org/simple --only-binary=:all: --require-hashes \
  -r requirements-documents-linux.txt -r requirements-vector-linux.txt
.venv/bin/python -m pip check
.venv/bin/python -IB -m unittest discover -s tests/unit -v
.venv/bin/python -IB -m unittest discover -s tests/integration -v
```

Rebuild native indexes from the approved chunks:

```sh
.venv/bin/python -IB -m rag_chatbot build-index --backend faiss
.venv/bin/python -IB -m rag_chatbot build-vector-index --backend faiss --activate
.venv/bin/python -IB -m rag_chatbot validate-index --backend faiss --manifest .rag-index/active.json
.venv/bin/python -IB -m rag_chatbot retrieve --backend faiss \
  --config configs/retrieval-remediation.yaml --question 'Gümüş zarf' --filter document_type=txt
```

To prepare the optional model CPU dependencies independently, choose an empty directory outside the checkout:

```sh
model_env="$(mktemp -d)/model-venv"
python3.12 -m venv "$model_env"
"$model_env/bin/python" -m pip --isolated --disable-pip-version-check install \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
  --only-binary=:all: --require-hashes -r requirements-model-cpu-linux.txt
"$model_env/bin/python" -m pip check
```

The model lock contains packages only. Stage approved weights separately after Cloud egress is authorized. Validate the published revision, license, sizes and hashes before loading. The recorded cloud runtime reached official PyPI and PyTorch sources. The provider's provisioning stage had no package setup script for the original README checkout, so its package reachability was not measured. See [runtime evidence](../evidence/remediation/cloud-environment.json) and [wheel inventory](../evidence/remediation/dependency-resolution.json).

## Part 06.8

The active PART 06.8 Cloud policy was verified against both the published configuration and live Hugging Face/official CDN requests. See [model acquisition](model-acquisition.md) for bounded acquisition, verification and reuse.
