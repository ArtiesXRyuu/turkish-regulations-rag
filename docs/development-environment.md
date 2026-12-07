# Development environment

> Historical environment and verification log for the earlier development stages. For current dependency locks, supported profiles and installation commands, use [installation](installation.md).

## Runtime choice

CPython 3.12 is the supported minor version for this foundation. The available local interpreter was 3.12.14. The branch is still supported upstream and provides all runtime and testing functionality needed here. Linux with CPython 3.12 is a portability target. Future binary wheel compatibility remains unverified. [Official Python support table](https://devguide.python.org/versions/)

The package uses only the standard library. Runtime and unittest resolution is an empty external graph, recorded in requirements-runtime.txt. The build backend is pinned in pyproject.toml and requirements-build.txt. No optional document or AI packages have been selected. unittest discovery uses tests/unit. There is no pytest dependency or conftest.

## Standard setup

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install .
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -I -B -m unittest discover -s tests/unit -v
.venv/Scripts/python.exe -m rag_chatbot --help
.venv/Scripts/rag-chatbot.exe --check-config configs/baseline.yaml
```

Linux target, NOT RUN:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m pip check
.venv/bin/python -I -B -m unittest discover -s tests/unit -v
.venv/bin/rag-chatbot --help
```

The package installs without external runtime dependencies. A normal source install needs the pinned build backend. Provide that backend through the official package source or a trusted local build environment.

## Verified Windows setup and limitations

The Windows Store stub failed to start and py -0p found no registered interpreter. The existing environment bundle (Codex distribution) supplied CPython 3.12.14 and setuptools 84.2.1. Bundled Python created an isolated .venv with pip 25.0.1. The official PyPI download attempt returned exit 1 and no candidate distribution. A normal network-dependent build is BLOCKED in this session. For the verified offline fallback, the bundle ran setuptools.build_meta.build_wheel('.venv/wheels') and the clean environment installed the resulting pure Python project wheel with pip --no-index --no-deps. Build and install exited 0. pip check exited 0. pip list reported only pip 25.0.1 and turkish-regulations-rag 0.1.0.

Both installed CLI help entry points exited 0. Installed-wheel unittest discovery exited 0 with 10 tests passed, 0 failed and 0 skipped. Tests cover imports with audit guards, local config, synthetic UTF-8 paths and input bounds, article boundaries and overlap, metadata and protocol doubles. Coverage, Linux, real document parsing, real model inference and retrieval benchmarks are NOT RUN.

## CPU and configuration

The baseline uses an explicit CPU offline profile. configs/baseline.yaml uses JSON syntax compatible with YAML 1.2 to avoid a configuration parser dependency. Only the runtime section activates settings. Historic model and generation settings are reference data. The loader rejects real_models enabled and non-CPU devices. Imports do not read configuration or initialize adapters. CLI config checking reads only the explicitly supplied path.

Observed hardware is the Intel i7-11800H, 16 visible logical processors and RTX 3050 Laptop GPU with 4 GiB VRAM, as recorded in Part 01. RAM is user-reported at 32 GB. GPU support may be optional later. Training, fine-tuning, LoRA, QLoRA and training dataset preparation are excluded from project scope.

The fixture reader assumes a project-controlled local root. It checks path components and links, bounds reads and decodes UTF-8 strictly. It is not a general upload sandbox for a directory concurrently controlled by an untrusted party.

## Source protection and final verification

PowerShell source hashing exited 0 before and after development. The primary archive's 952-entry manifest remained 0E3E8EE7849C8E71A86F7EEF5A292E793413218D48F461A1FBFB1B47A754A31E. The second presentation copy matched SHA-256 031BE6BD8AD2AA970D3534F7EDFA88E0313B15451A2F3FB5831B1ABF3E287EE7 in both passes. The three preserved source texts also matched the Part 01 transfer manifest.

The final PowerShell check exited 0. It enumerated the workspace for reparse points and scanned 30 project files, excluding generated build files and .venv. Credential patterns had zero matches. The application's source files had zero matches for the checked Colab, network and unsafe serialization mechanisms. The installed CLI accepted the baseline configuration and returned the CPU offline 500/50 profile.

Part 03 readiness is CONDITIONAL pending separate approval. The verified Windows foundation supports a synthetic baseline. Fresh build backend retrieval, Linux validation, token revocation and real corpus rights remain open.

## Part 03 environment and native dependency diagnosis

Reused CPython 3.12.14, pip 25.0.1 and bundled setuptools 84.2.1. The existing Windows environment accepts cp312-cp312-win_amd64 and had no matching local wheel cache. An official FAISS wheel with that tag exists. The isolated connection probe failed at getaddrinfo with Windows error 11001 before HTTPS could start. The official PyPI pip download exited 1. TLS and proxy behavior beyond DNS could not be verified. No index or TLS policy was overridden.

The 0.2.0 wheel installed offline and pip check passed. Both test suites ran successfully with two native FAISS skips. See the [baseline evidence](../evidence/baseline/) and [baseline notes](baseline-pipeline.md).

## Part 04 parser verification

The official PyPI DNS probe again returned Windows error 11001. The local wheel cache had no parser artifacts. The bundled CPython 3.12.14 runtime already contained the parser graph in requirements-documents.txt. Bundled pip check passed. The independent environment installed the project 0.3.0 wheel offline and its pip check passed. The optional parsers are not installed in that environment. The verified execution invoked the bundled interpreter with the project wheel's site-packages appended explicitly, then ran the actual parser and CLI tests. No site-packages settings were persisted globally. Normal installation of the documents extra and Linux verification remain open.

Run the parser integration suite with `python -m unittest discover -s tests/integration -p test_ingestion.py -v` in an environment with the project and the pinned parser graph installed. ReportLab 4.4.9 and Pillow authored the checked-in fictional PDF fixtures using the local Windows Arial font. The retained fixtures can be tested without authoring tools. FAISS troubleshooting remains scheduled for Part 05.

The Part 04 verification matrix and executed test results are in [ingestion evidence](../evidence/ingestion/).

## Part 05 dependency and CPU profile verification

The Windows wheel build used bundled CPython 3.12.14 and setuptools 84.2.1. The isolated virtual environment installed 0.4.0 offline with pip 25.0.1 and passed pip check. The verified parser profile uses the same bundled graph as Part 04, including pdfplumber 0.11.9, python-docx 1.2.0 and openpyxl 3.1.5. Bundled NumPy 2.3.5 is present. FAISS, Torch, Transformers, a model tokenizer runtime and ONNX Runtime were unavailable in the inspected environments. No matching wheel or approved model snapshot was found. The bounded PyPI resolver probe returned Windows 11001. The native profile exited 2 in both the Part 03 and Part 05 CLI. B02 remains BLOCKED.

With authorized package access, the Windows CPython 3.12 x64 candidate is faiss-cpu 1.13.2. Its published wheel is faiss_cpu-1.13.2-cp312-cp312-win_amd64.whl, SHA-256 b82c01d30430dd7b1fa442001b9099735d1a82f6bb72033acdc9206d5ac66a64. This is a reviewed candidate, not a resolved lock. See the [PyPI release artifacts and notices](https://pypi.org/project/faiss-cpu/1.13.2/#files) and [FAISS MIT license](https://github.com/facebookresearch/faiss/blob/main/LICENSE), reviewed 2026-12-01. NumPy is BSD-3-Clause. Do not introduce optional packages into the core graph by copying bundles.

In a Windows CPython 3.12 project venv with authorized PyPI access:

```powershell
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -r requirements-documents.txt
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: faiss-cpu==1.13.2
python -m pip check
python -m unittest discover -s tests/integration -p test_pipeline.py -v
python -m rag_chatbot build-index --backend faiss
python -m rag_chatbot build-vector-index --backend faiss
```

Record the resolved NumPy and other transitive wheel versions only after the matching artifacts install and tests execute. Part 05 corpus CLI and integration evidence ran via the trusted bundled interpreter with the installed project wheel's site-packages added for that process. Normal document dependency installation into the independent venv, Linux and peak RAM measurement remain open. Junction creation for the local test was denied by the environment before the proposed exercise. Existing project path attributes were still checked. See [Part 05 evidence](../evidence/indexing/).

## Part 06 verification

The bundled CPython 3.12.14 and setuptools 84.2.1 built the 0.5.0 wheel. The independent venv installed it offline with pip 25.0.1 and pip check passed. A bounded PyPI DNS probe again returned Windows 11001, and no matching cached native wheel was found. The bundled environment still supplies NumPy 2.3.5 and the Part 04 parser graph. No FAISS, Torch, Transformers or ONNX Runtime was found. Use the authorized package and native verification commands from Part 05 when access is available. Local reranker staging requires a separately verified CPU model/runtime and resource check. No dependencies were installed globally.

Forty-one core unit tests passed. Five baseline integration tests passed with two native FAISS skips. Twelve bundled parser/index/retrieval integration tests passed. CLI reproduction and the Part 03–05 regressions passed. See [Part 06 evidence](../evidence/retrieval/).

## Verified Part 06.5 Linux profiles

CPython 3.12.14 on Debian 13 x86_64 ran the dependency-free core and the independent Linux wheel profiles. The principal optional versions are pdfplumber 0.11.9, python-docx 1.2.0, openpyxl 3.1.5, FAISS CPU 1.16.0 and NumPy 2.5.5. The CPU model runtime is separated from the project environment. Check the [installation commands](cloud-environment-setup.md#part-065-linux-verification) and [wheel identities and dependency metadata](../evidence/remediation/dependency-resolution.json). The locks describe Linux wheel artifacts for this CPython profile. The original Windows environments and measurements remain documented above.
