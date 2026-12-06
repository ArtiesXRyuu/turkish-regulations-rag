# Testing and Reproducibility Guide

- **Project Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE`
- **Test Framework:** `pytest==9.2.0` (`--strict-markers --strict-config --import-mode=importlib`) + `pytest-cov==7.1.0`
- **Verified Deterministic Regression Baseline:** **`214` model-free deterministic tests passed**, **`150` subtests passed**, **`2` separate Linux `os_isolation` tests passed**, **`0` failures**, **`0` skips** (`--require-optional`)

---

## 1. Test Suite Organization (`tests/`)

| Directory / Marker | Scope | Optional Dependencies Required |
|---|---|---|
| `tests/unit/` (`@pytest.mark.unit`, `model_free`) | Core CLI, normalization, Turkish question analysis, evidence bundling, factual verification, polarity, conflict screening, Path B safety patch (`F-01`–`F-08`), frozen manifest/identity immutability | Core package + `requirements-test.txt` only |
| `tests/integration/` (`@pytest.mark.integration`, `model_free`) | Multi-format TXT/PDF/DOCX/XLSX ingestion, native FAISS lifecycle, hybrid retrieval, format-invariance & `14/14` metamorphic checks, shared `AnswerService` `DETERMINISTIC_EXTRACTIVE` end-to-end contract | Document parsers + native FAISS (`requirements-documents-linux.txt` + `requirements-vector-linux.txt` or `requirements-documents-vector-windows.txt`) |
| `tests/security/` (`@pytest.mark.security`, `os_isolation`) | Spawned worker Linux `libseccomp` network denial (`EPERM` against live loopback listener) and fail-closed refusal without fallback | Linux + `requirements-security-linux.txt` |
| `tests/ui/` (`@pytest.mark.e2e`, `network`, `model_free`) | Loopback Gradio `6.33.0` app mounting (`DETERMINISTIC_EXTRACTIVE` and legacy modes), queue concurrency cap, timeout recovery, citation card escaping, route/origin security | Linux + `requirements-ui-linux.txt` + document/vector locks |
| `tests/model_runtime/` (`@pytest.mark.actual_model`, `slow`) | Historical opt-in local safetensors snapshot tests (`BERT`, `Qwen3-Embedding-0.6B`, `BGE`, `mDeBERTa`, `Qwen3-0.6B`) | Explicit `--actual-model` flag + reviewed local `.rag-models/` snapshots (never downloads weights) |

---

## 2. Verified Verification Commands

Run all commands from the repository root using the isolated CPython 3.12 virtual environment:

### 2.1 Full Model-Free Deterministic Suite (Linux, All Optional Profiles Installed)

```bash
.venv/bin/pytest -m "model_free and not os_isolation" --require-optional -q
```

Expected baseline: **`214 passed, 7 deselected, 150 subtests passed`**.

### 2.2 Staged CI Selectors (Matching `.github/workflows/ci.yml`)

```bash
# Linux CI Stage 1 — core-only unit contracts
.venv/bin/python -I -m pytest -m unit --require-optional

# Linux CI Stage 2 — integration, security (non-os_isolation), and local Gradio UI
.venv/bin/python -I -m pytest -m "(integration or security or e2e) and not os_isolation" --require-optional

# Windows CI Stage 1 — portable unit contracts
.venv\Scripts\python.exe -I -m pytest -m "unit and not linux" --require-optional

# Windows CI Stage 2 — portable integration and security boundaries
.venv\Scripts\python.exe -I -m pytest -m "(integration or security) and not linux" --require-optional
```

### 2.3 Linux Worker Network-Isolation Checks (`libseccomp`)

```bash
# Unit-level Candidate B seccomp & worker network checks
.venv/bin/pytest tests/unit/test_part_10_1b_candidate_b.py -k "seccomp or network" -q

# Live Linux kernel libseccomp enforcement (2 tests)
.venv/bin/pytest tests/security/test_worker_isolation.py -v
```

### 2.4 Static Security, Repository History, and Historical Evidence Integrity

```bash
# High-severity static security scan (must exit 0 with 0 findings)
.venv/bin/bandit -q -lll -r src scripts

# JSON validity, secret scanning across all reachable Git history blobs, and protected historical evidence check
.venv/bin/python scripts/check_repository_security.py --history

# Frozen historical manifests (PART 10.1b 36 files, PART 10.1c, PART 10.1d 38 files) & patched identity hashes
.venv/bin/pytest tests/unit/test_part_10_1c_benchmark.py tests/unit/test_part_10_1d_remediation.py -q
```

---

## 3. Transparent Disclosure of the 7 Deselected Tests

When running `-m "model_free and not os_isolation"`, exactly **7** of the **221** collected tests are deselected:
- **`2` Linux `os_isolation` tests** (`tests/security/test_worker_isolation.py`) — executed separately above and **passed (`2/2`)** on Linux.
- **`5` historical `actual_model` tests** (`tests/model_runtime/test_local_generation.py` [1] and `tests/model_runtime/test_pretrained_snapshots.py` [4]) — **not rerun** under the PART 10.1d Path B and PART 11 zero-download boundary because they expect historical PART 06.8/07 snapshots (`Qwen3-Embedding-0.6B`, `BAAI/bge-reranker-v2-m3`, `mDeBERTa-v3-base-mnli-xnli`, `Qwen3-0.6B`) that are not required for the preferred `DETERMINISTIC_EXTRACTIVE` profile. Actual pinned `dbmdz/bert-base-turkish-cased` + native `FAISS` runtime execution is independently verified in `evidence/part-11-demo/demonstration-records.json`, `evidence/part-11-demo/cli-verification.json`, and `evidence/part-11-demo/ui-verification.json`.

---

## 4. Continuous Integration (`.github/workflows/ci.yml`)

GitHub Actions (`Model-free verification`) runs automatically on pull requests and pushes to `main` across both **`ubuntu-latest / Python 3.12`** and **`windows-latest / Python 3.12`** with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`:
1. Installs hash-locked build/test wheels and validates `pip check`.
2. Runs core unit contracts (`--require-optional` converts any accidental skip into a failure).
3. Installs platform-appropriate document, vector, and (on Linux) UI + security hash-locked wheels.
4. Runs integration, security, and (on Linux) local test-double Gradio UI tests.
5. Runs `scripts/check_repository_security.py --history` on both OSes and `bandit -q -lll -r src scripts` on Linux.
