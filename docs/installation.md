# Reproducible Installation, Deterministic Quick-Start, and Optional Hybrid Guide

- **Project Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`
- **Supported Python Version:** CPython `3.12` (`>=3.12,<3.13`, verified on `3.12.16` Linux and `3.12.x` Windows CI)
- **Hardware Profile:** CPU-first (`AVX2` recommended for local BERT/GGUF inference; no GPU required)

---

## 1. Platform Compatibility Matrix

| Capability | Linux x86_64 (`Ubuntu 24.04` verified) | Windows x64 (`windows-latest` CI verified) |
|---|---|---|
| Core package & model-free unit tests | **Verified** (local + GitHub Actions CI) | **Verified** (`unit and not linux`, GitHub Actions CI) |
| Document parsers (`pdfplumber`, `python-docx`, `openpyxl`) & native CPU `FAISS` | **Verified** (local + GitHub Actions CI) | **Verified** (`requirements-documents-vector-windows.txt`, GitHub Actions CI) |
| Local Gradio UI (`gradio==6.33.0`) & loopback browser verification | **Verified** (`requirements-ui-linux.txt`) | **Not validated in CI** (Linux UI lock only) |
| Local pretrained Turkish BERT (`dbmdz/bert-base-turkish-cased`) | **Verified** (`requirements-model-cpu-linux.txt`) | **Not validated** (CPU model lock is Linux x86_64) |
| Experimental `llama.cpp b13019` GGUF worker (`Qwen3-1.7B-GGUF:Q8_0`) | **Verified** (pinned Ubuntu x64 binary + `libseccomp`) | **Not supported / not validated** (no Windows GGUF runtime or `libseccomp` policy) |

---

## 2. Clean Clone and Staged Hash-Locked Installation

### 2.1 Clone and Create Isolated CPython 3.12 Virtual Environment

```bash
git clone https://github.com/ArtiesXRyuu/turkish-regulations-rag.git
cd turkish-regulations-rag
python3.12 -m venv .venv
```

> **Note:** On Windows x64, create the environment with `py -3.12 -m venv .venv` and substitute `.venv\Scripts\python.exe` for `.venv/bin/python`. Do not use a symlinked `.venv` (`scripts/setup_cloud.sh` rejects linked virtual environments).

### 2.2 Staged Dependency Installation (Linux x86_64)

All repository dependency profiles are hash-locked against official PyPI (and the official PyTorch CPU wheel index for CPU models) with `--only-binary=:all: --require-hashes`:

```bash
# Stage 1: Core package and test runner (model-free)
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --only-binary=:all: --require-hashes -r requirements-build-locked.txt -r requirements-test.txt
.venv/bin/python -m pip --isolated install --no-deps --no-build-isolation --no-index -e .
.venv/bin/python -m pip check
.venv/bin/python -I -m pytest -m unit --require-optional

# Stage 2: Optional document parsers (PDF/DOCX/XLSX) and native CPU FAISS
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --only-binary=:all: --require-hashes -r requirements-documents-linux.txt -r requirements-vector-linux.txt
.venv/bin/python -m pip check

# Stage 3: Optional CPU pretrained runtime (PyTorch CPU + Transformers + safetensors)
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu --only-binary=:all: --require-hashes \
  -r requirements-model-cpu-linux.txt

# Stage 4: Optional loopback Gradio UI + Linux security tools (install UI AFTER CPU model lock)
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --only-binary=:all: --require-hashes -r requirements-ui-linux.txt -r requirements-security-linux.txt
.venv/bin/python -m pip check
.venv/bin/python -I -c "import rag_chatbot; print(rag_chatbot.__file__)"
```

> **Install Ordering Note:** Install `requirements-ui-linux.txt` **after** `requirements-model-cpu-linux.txt` so the compatible `tomlkit` pin is preserved cleanly. Verify `rag_chatbot.__file__` points inside your active checkout rather than a stale installed wheel.

### 2.3 Windows x64 Model-Free & Document/Vector Installation

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple `
  --only-binary=:all: --require-hashes -r requirements-build-locked.txt -r requirements-test.txt
.venv\Scripts\python.exe -m pip --isolated install --no-deps --no-build-isolation --no-index .
.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple `
  --only-binary=:all: --require-hashes -r requirements-documents-vector-windows.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -I -m pytest -m "unit and not linux" --require-optional
.venv\Scripts\python.exe -I -m pytest -m "(integration or security) and not linux" --require-optional
```

---

## 3. Pinned Local Model Artifact Preparation (`.rag-models/`)

All model weights, descriptors, and optional GGUF runtime binaries live inside the Git-ignored `.rag-models/` directory at the repository root. Interactive startup and inference run strictly offline (`local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True`, `token=False`) and fail closed if any file size or SHA-256 digest mismatches the pinned inventory.

### 3.1 Required Model for Preferred `DETERMINISTIC_EXTRACTIVE` Profile

| Artifact | Official Source | Immutable Revision | License | Expected SHA-256 |
|---|---|---|---|---|
| **Turkish BERT** (`dbmdz/bert-base-turkish-cased`) | Hugging Face (`dbmdz/bert-base-turkish-cased`) | `b6e1de16c983e0f2c70664591ea3f22810072608` | MIT | `model.safetensors`: `18e29c6c61a046ab18fa48aeec3dce1285b09c5648d9ba68da1474940b9a9fcd` (`444,996,256` bytes)<br>`config.json`: `3be8dbe74813f59a252773db34bd67640166d36c507ded3b06b55f91f05ce78a`<br>`tokenizer_config.json`: `abb7cc8c813870875157e0dff63bc21bb521d4b5d3c35c2eb9facaee4fd9532f`<br>`vocab.txt`: `ca72d2012b1e46ed42f5df2dc9675f9da0b37a481601785cb4dff91f67fcca65` |

Acquire Turkish BERT into `.rag-models/` on a fresh Linux machine (writes `.rag-models/part-06.7-bert.json` and its verified snapshot directory; **not rerun during PART 11** because the verified snapshot is already present):

```bash
timeout 360 .venv/bin/python -B scripts/acquire_part_06_7_models.py bert --seconds 330 --workers 6
```

### 3.2 Optional Artifacts for Experimental Hybrid Profile & Historical Research

| Artifact | Official Source | Immutable Revision / Tag | License | Expected SHA-256 |
|---|---|---|---|---|
| **Qwen3-1.7B GGUF** (`Qwen3-1.7B-Q8_0.gguf`) | Hugging Face (`Qwen/Qwen3-1.7B-GGUF`) | `90862c4b9d2787eaed51d12237eafdfe7c5f6077` | Apache-2.0 | `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a` (`1,834,426,016` bytes) |
| **llama.cpp Runtime** (`llama-b13019-bin-ubuntu-x64.tar.gz`) | GitHub (`ggml-org/llama.cpp`) | `b13019` | MIT | `f9f088c9ec75e5a6efbd601edaabba8007d047ceba416d02200c9d02c5812c16` (`23,809,332` bytes; 17 pinned `.so` files verified in `src/rag_chatbot/grounded/gguf_runtime.py`) |
| **Qwen3-4B GGUF** (historical M4 study only) | Hugging Face (`Qwen/Qwen3-4B-GGUF`) | `bc640142c66e1fdd12af0bd68f40445458f3869b` | Apache-2.0 | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` (`2,497,280,256` bytes) |
| **Qwen3-0.6B** (legacy PART 07 `grounded-v1` default) | Hugging Face (`Qwen/Qwen3-0.6B`) | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | Verified via `scripts/acquire_part_07_model.py` & `src/rag_chatbot/grounded/inventory.py` |
| **Historical PART 06.8 models** (`Qwen3-Embedding-0.6B`, `BAAI/bge-reranker-v2-m3`, `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) | Hugging Face | `97b0c614...`, `953dc6f6...`, `8adb042d...` | Apache-2.0 / MIT | Exact file hashes pinned in `src/rag_chatbot/model_inventory.py` (not required for `DETERMINISTIC_EXTRACTIVE`) |

### 3.3 Expected `.rag-models/` Layout & Offline Verification

```text
.rag-models/
├── part-06.7-bert.json
├── <descriptor-sha256>-snapshot/         # Verified dbmdz/bert-base-turkish-cased files
├── gguf/                                 # Optional hybrid profile only
│   └── Qwen3-1.7B-Q8_0.gguf
└── llama-cpp-b13019/                     # Optional hybrid profile only (extracted via safe_stage_extract_tar)
    └── llama-b13019/
```

Verify pinned Turkish BERT and optional GGUF artifacts offline before running:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python -c "
from pathlib import Path
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.model_inventory import MODELS, verify_artifacts
root = Path('.rag-models')
desc, chk = read_json(root, Path('part-06.7-bert.json'), 131072)
verify_artifacts(root / f'{chk}-snapshot', MODELS['bert']['files'])
print('Verified Turkish BERT:', desc['spec']['model_id'], desc['spec']['revision'])
"
```

---

## 4. Deterministic Research Quick-Start (`DETERMINISTIC_EXTRACTIVE`)

This is the **preferred local research demonstration profile**. It runs real pinned Turkish BERT embeddings + native CPU FAISS + BM25 + Weighted RRF + independent factual verification through the shared `AnswerService`, performing **zero generation-model calls**.

### 4.1 Corpus and Index Verification

The approved synthetic development corpus (`7` fictional fixtures across `TXT`, `PDF`, `DOCX`, `XLSX`) is defined by `configs/indexing.yaml` and verified automatically against `evidence/indexing/index-manifest.json` on startup. Because these synthetic development fixtures carry `status=UNKNOWN` (undated), interactive commands require `--allow-undated-fixtures` (omitting it demonstrates fail-closed `UNCERTAIN_EFFECTIVE_STATUS` abstention).

You can inspect the synthetic corpus and baseline index independently:

```bash
.venv/bin/python -m rag_chatbot validate-manifest --input evidence/ingestion/document-manifest.json
.venv/bin/python -m rag_chatbot build-chunks
```

### 4.2 Verified CLI `answer` Command (Real Turkish BERT + Native FAISS)

> **Critical Operational Requirement:** On the CLI (`answer`), you **must** explicitly specify `--backend faiss --embedding-descriptor part-06.7-bert.json`. If omitted, `prepare_engine` falls back to `HashProvider` (`python-test-double`) from `configs/retrieval-part-06-8.yaml`. Do not mistake a `HashProvider` fallback for real dense retrieval.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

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

**Expected Result:**
- `status`: `"ANSWERED"`, `mode`: `"DETERMINISTIC_EXTRACTIVE"`
- `diagnostics.architecture`: `"candidate-b-deterministic-v1"`, `diagnostics.model_calls`: `0`
- `citations`: 1 validated citation (`academic-calendar.txt`, Article `1`, Paragraph `2`, quote `"Yenileme için mercan belgesi sunulur."`)
- Caveat: `"Bu yanıt kurgusal test kaynaklarına dayanır. Kaynağın yürürlük durumu doğrulanmamıştır."`

### 4.3 Verified Local Loopback Gradio UI (`serve`)

The `serve` command binds strictly to loopback (`127.0.0.1`), disables public sharing (`share=False`), and automatically uses native `FAISS` + `part-06.7-bert.json` in `DETERMINISTIC_EXTRACTIVE` mode:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

.venv/bin/python -m rag_chatbot serve \
  --mode DETERMINISTIC_EXTRACTIVE \
  --retrieval-config configs/retrieval-part-06-8.yaml \
  --generation-config configs/generation-part-10-1d-deterministic-research.yaml \
  --embedding-descriptor part-06.7-bert.json \
  --allow-undated-fixtures
```

- Open `http://127.0.0.1:7860` on the local machine (use `--port 7864` if `7860` is busy).
- **Expected Health Endpoint (`GET /healthz`):** `ready: true`, `state: "READY"`, `mode: "DETERMINISTIC_EXTRACTIVE"`, `architecture: "candidate-b-deterministic-v1"`, `backend: "FAISS"`, `embedding_model: "dbmdz/bert-base-turkish-cased"`, `model_ready: false`, `generation_model: null`.
- **Expected UI Labels:** Mode badge `"Deterministik çıkarımsal araştırma profili (LLM kullanılmıyor)"`, Model status `"LLM kullanılmıyor (deterministik çıkarım)"`, and prominent synthetic-corpus warning banner.

---

## 5. Optional Experimental Hybrid Research Guide (`Qwen3-1.7B-GGUF:Q8_0`)

> **Experimental Status:** This profile is **not** the primary demonstration mode and is **not** promoted to production. On the frozen pre-patch PART 10.1d benchmark it yielded `+0` net strict questions vs the deterministic profile (`McNemar p = 1.0`) at an `8.4x` warm `p95` CPU latency cost (`31.867 s` vs `3.783 s`).

### 5.1 Prerequisites & Security Enforcement (Linux x86_64 Only)

- Requires verified `.rag-models/part-06.7-bert.json` snapshot, `.rag-models/gguf/Qwen3-1.7B-Q8_0.gguf` (`SHA-256: 061b54da...`), and `.rag-models/llama-cpp-b13019/` (17 pinned `.so` files).
- Requires Linux `libseccomp` (`requirements-security-linux.txt`). Candidate B local GGUF execution **mandates** `network_denied=True` inside `ModelWorker` (`AnswerService` fails closed with `WORKER_ISOLATION_UNAVAILABLE` if `libseccomp` cannot be applied).
- Enforces bounded load timeout (`60 s`) and per-request deadline (`timeout_seconds: 30` in `configs/generation-part-10-1b-candidate-b.yaml`, configurable via `--timeout`).
- Recommended free RAM headroom: `>= 3.0 GiB` (measured peak parent RSS `~811 MiB` + worker RSS `~2103 MiB`).

### 5.2 Local-Only Hybrid CLI and UI Invocation

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

# Experimental hybrid CLI invocation (mandatory Linux libseccomp network denial)
.venv/bin/python -m rag_chatbot answer \
  --question "Kayıt yenilemede hangi belge verilir?" \
  --config configs/retrieval-part-06-8.yaml \
  --generation-config configs/generation-part-10-1b-candidate-b.yaml \
  --mode LOCAL_PRETRAINED \
  --backend faiss \
  --embedding-descriptor part-06.7-bert.json \
  --generation-descriptor qwen3-1.7b-q8_0 \
  --deny-worker-network \
  --timeout 60 \
  --allow-undated-fixtures \
  --format json

# Experimental hybrid loopback Gradio UI
.venv/bin/python -m rag_chatbot serve \
  --mode LOCAL_PRETRAINED \
  --retrieval-config configs/retrieval-part-06-8.yaml \
  --generation-config configs/generation-part-10-1b-candidate-b.yaml \
  --embedding-descriptor part-06.7-bert.json \
  --generation-descriptor qwen3-1.7b-q8_0 \
  --deny-worker-network \
  --allow-undated-fixtures
```

---

## 6. Troubleshooting

| Symptom | Cause | Resolution |
|---|---|---|
| `UNCERTAIN_EFFECTIVE_STATUS` on development fixtures | Synthetic development fixtures have `status=UNKNOWN` | Add `--allow-undated-fixtures` explicitly for synthetic fixture demos |
| `ValueError: Deterministic research configuration cannot run in LOCAL_PRETRAINED mode` | Incompatible mode/config pair | Use `--mode DETERMINISTIC_EXTRACTIVE` with `configs/generation-part-10-1d-deterministic-research.yaml` |
| CLI returns `PYTHON_DOT_PRODUCT_TEST_DOUBLE` / `hash-test-double-v1` | Omitted `--backend faiss --embedding-descriptor part-06.7-bert.json` on CLI | Pass both flags explicitly as shown in Section 4.2 |
| `WORKER_ISOLATION_UNAVAILABLE` in hybrid mode | `libseccomp` missing or blocked on non-Linux OS | Install `requirements-security-linux.txt` on Linux x86_64, or use `DETERMINISTIC_EXTRACTIVE` |
| `Model artifact hash mismatch` / `FileNotFoundError` | Missing or corrupted `.rag-models/` snapshot | Re-verify `.rag-models/` against Section 3.1/3.2 hashes; never bypass verification |
| Port `7860` already in use | Local service bound to `7860` | Pass `--port 7864` (loopback only) |
| Stale `rag_chatbot` imported from `site-packages` | Non-editable wheel shadows checkout | Reinstall editable: `.venv/bin/python -m pip install --no-deps --no-build-isolation --no-index -e .` |
