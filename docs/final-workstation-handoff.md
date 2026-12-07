# Final Physical Linux Workstation Handoff Guide

> **Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE` (`0.9.0.dev0`)
> **Scope Notice:** The commands in this guide were verified on a remote Linux x86_64 CPython 3.12 environment. They have **not** been executed on the user's separate physical Linux workstation (~32 GB RAM). Treat physical-workstation execution as a pending manual user verification step. No GPU inference is required.

---

## 1. Prerequisites

- **Operating System:** Linux x86_64 (Ubuntu 24.04 recommended; glibc >= 2.39 for pinned `llama.cpp b13019` if using optional hybrid mode).
- **Python:** CPython `3.12` (`python3.12`, `python3.12-venv`).
- **System Libraries:** `git`, `curl`, `libseccomp2` (required for Linux `libseccomp` network-denied worker isolation tests and optional GGUF worker).
- **Hardware:** Standard x86_64 CPU with ~32 GB RAM (CPU-only; no GPU, CUDA, or training required).
- **Network / Privacy Rules:** Keep real institutional regulations, tokens, and model caches strictly outside Git. Never bind the Gradio UI to `0.0.0.0` or enable `share=True`.

---

## 2. Repository Clone or Update

Clone the private repository (or update an existing local checkout) and check out `main` after merging the PART 12 PR (or the authorized branch `part-12-final-delivery`):

```bash
# Fresh clone (requires authenticated GitHub access to the private repository)
git clone https://github.com/ArtiesXRyuu/turkish-regulations-rag.git
cd turkish-regulations-rag

# Or update an existing checkout
git fetch origin
git checkout main
git pull --ff-only origin main
```

Verify repository status and package version (`0.9.0.dev0`):

```bash
git rev-parse --abbrev-ref HEAD
git rev-parse HEAD
python3.12 -c "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']['version'])"
```

---

## 3. Isolated Virtual Environment & Hash-Locked Installation

Create a dedicated CPython 3.12 virtual environment and install dependencies from official PyPI sources using the repository's staged hash-locked requirements (same flow as `scripts/setup_cloud.sh`):

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes \
  -r requirements-build-locked.txt \
  -r requirements-test.txt \
  -r requirements-documents-linux.txt \
  -r requirements-vector-linux.txt \
  -r requirements-ui-linux.txt \
  -r requirements-security-linux.txt

.venv/bin/python -m pip --isolated install --no-deps --no-build-isolation --no-index .
.venv/bin/python -m pip check
```

To enable real local `dbmdz/bert-base-turkish-cased` inference on CPU, also install the pinned Linux CPU model runtime lock:

```bash
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes \
  -r requirements-models-cpu-linux.txt
.venv/bin/python -m pip check
```

Verify native CPU `FAISS` is active:

```bash
.venv/bin/python -c "import faiss; print('faiss version:', faiss.__version__)"
```

---

## 4. Approved Model Artifact Preparation & SHA-256 Verification

All model artifacts are stored outside Git under `.rag-models/` (gitignored). The preferred demonstration mode (`DETERMINISTIC_EXTRACTIVE`) requires **only** the pinned Turkish BERT embedding model (`~445 MB`); it makes **zero** generation-model calls.

| Artifact | Revision | File | Expected SHA-256 |
|---|---|---|---|
| `dbmdz/bert-base-turkish-cased` | `b6e1de16c983e0f2c70664591ea3f22810072608` | `model.safetensors` (`444,996,256` B) | `18e29c6c61a046ab18fa48aeec3dce1285b09c5648d9ba68da1474940b9a9fcd` |

If `.rag-models/` is not already populated on the workstation, acquire the pinned BERT snapshot using the repository's verified acquisition script (see `docs/installation.md` and `docs/model-acquisition.md` for full file-by-file SHA-256 hashes):

```bash
.venv/bin/python scripts/acquire_part_06_7_models.py --models bert
```

Verify exact SHA-256 integrity of all pinned BERT files against `src/rag_chatbot/model_inventory.py`:

```bash
.venv/bin/python -c "
from pathlib import Path
from rag_chatbot.model_inventory import MODELS, verify_artifacts
verify_artifacts(Path('.rag-models/part-06.7/bert'), MODELS['bert']['files'])
print('BERT artifact inventory and SHA-256 verified OK')
"
```

---

## 5. Synthetic Corpus Preparation & Deterministic CLI Smoke Test

The repository ships with 7 approved synthetic fixtures (`17` indexed chunks) used automatically by the CLI and UI. Always pass **`--backend faiss --embedding-descriptor part-06.7-bert.json`** explicitly so the CLI loads real pinned Turkish BERT + native `FAISS` instead of falling back to the model-free `HashProvider` test double:

```bash
# 1. Model-free baseline smoke check
.venv/bin/python -m rag_chatbot --help
.venv/bin/python -m rag_chatbot build-index

# 2. Preferred zero-LLM DETERMINISTIC_EXTRACTIVE CLI smoke test (real Turkish BERT + native FAISS)
.venv/bin/python -m rag_chatbot answer \
  --question "Kayıt yenilemede hangi belge verilir?" \
  --config configs/retrieval-part-06-8.yaml \
  --generation-config configs/generation-part-10-1d-deterministic-research.yaml \
  --mode DETERMINISTIC_EXTRACTIVE \
  --backend faiss \
  --embedding-descriptor part-06.7-bert.json \
  --allow-undated-fixtures \
  --format json
```

Expected key fields in JSON output:
- `"status": "ANSWERED"`
- `"mode": "DETERMINISTIC_EXTRACTIVE"`
- `"diagnostics.model_calls": 0`
- `"citations"`: 1 verified citation (`[S1]` `academic-calendar.txt` Art 1(2), quote `"Yenileme için mercan belgesi sunulur."`).

Omitting `--allow-undated-fixtures` intentionally returns `"status": "UNCERTAIN_EFFECTIVE_STATUS"` (`NO_ELIGIBLE_SOURCE`, `0` citations) because the 7 synthetic fixtures carry `effective_status = UNKNOWN`.

---

## 6. Local Gradio UI Startup, Health Check & Loopback Access

Start the Turkish research interface bound strictly to `127.0.0.1` (public sharing, uploads, file routes, and telemetry disabled):

```bash
.venv/bin/python -m rag_chatbot serve \
  --mode DETERMINISTIC_EXTRACTIVE \
  --retrieval-config configs/retrieval-part-06-8.yaml \
  --generation-config configs/generation-part-10-1d-deterministic-research.yaml \
  --embedding-descriptor part-06.7-bert.json \
  --allow-undated-fixtures
```

### Expected Startup & Health Panel

- **Loopback URL:** Open `http://127.0.0.1:7860` (or the configured `--port`) in a local browser on the same workstation.
- **Health Endpoint (`/healthz`):** `ready: true`, `state: "READY"`, `mode: "DETERMINISTIC_EXTRACTIVE"`, `index_ready: true`, `model_ready: false`, `live: true`.
- **UI Indicators:** Zero-LLM mode badge, synthetic corpus warning banner, `FAISS` + `dbmdz/bert-base-turkish-cased` health metadata, and validated `[S1]`/`[S2]` source cards on supported queries.

### Shutdown Procedure

Press `Ctrl+C` in the terminal running `rag_chatbot serve` to stop the loopback Gradio server cleanly and release the bound port.

---

## 7. Optional Experimental Hybrid Profile (`Qwen3-1.7B-GGUF:Q8_0`)

The opt-in hybrid profile (`configs/generation-part-10-1b-candidate-b.yaml`) is preserved for research comparison only. It requires:
1. Pinned `Qwen/Qwen3-1.7B-GGUF` (`90862c4b9d2787eaed51d12237eafdfe7c5f6077`, `Qwen3-1.7B-Q8_0.gguf`, `1,834,426,016` B, SHA-256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`).
2. Pinned `ggml-org/llama.cpp` `b13019` (`llama-b13019-bin-ubuntu-x64.tar.gz`, SHA-256 `f9f088c9ec75e5a6efbd601edaabba8007d047ceba416d02200c9d02c5812c16`).
3. Linux `libseccomp2` for mandatory kernel-enforced worker network denial (`worker_network_denied = True`).

See `docs/installation.md` for full hybrid setup instructions. Note that on the locked unseen PART 10.1d benchmark (pre-patch), hybrid mode paid ~8.4x higher p95 latency (`31.867 s` vs `3.783 s`) with `+0` statistically significant net gain (`McNemar p = 1.0`), so `DETERMINISTIC_EXTRACTIVE` remains the preferred local demonstration mode.

---

## 8. Troubleshooting

| Symptom | Likely Cause | Resolution |
|---|---|---|
| `UNCERTAIN_EFFECTIVE_STATUS` on synthetic questions | `--allow-undated-fixtures` was omitted | Pass `--allow-undated-fixtures` for undated synthetic demo records |
| CLI uses `HashProvider` instead of Turkish BERT | Missing `--backend faiss --embedding-descriptor part-06.7-bert.json` | Pass both flags explicitly on `rag_chatbot answer` |
| `ValueError: Model artifact hash mismatch` or missing `.rag-models/` | Local BERT cache missing or corrupted | Re-run acquisition and verify SHA-256 via `verify_artifacts` |
| `libseccomp` test or GGUF worker fails on Linux | `libseccomp2` shared library not installed | Install `libseccomp2` via `sudo apt-get install libseccomp2` |
| Port `7860` already in use | Previous Gradio instance still running | Stop previous process or pass `--port 7864` (still bound to `127.0.0.1`) |
