# Reproducible installation

The following staged sequence uses a fresh CPython 3.12 environment and the repository's verified wheel pins. Run from a clean checkout with a Python standard-library virtual environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --only-binary=:all: --require-hashes -r requirements-build-locked.txt -r requirements-test.txt
.venv/bin/python -m pip --isolated install --no-deps --no-build-isolation --no-index .
.venv/bin/python -m pip check
.venv/bin/python -I -m pytest -m unit --require-optional

.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --only-binary=:all: --require-hashes -r requirements-documents-linux.txt -r requirements-vector-linux.txt
.venv/bin/python -m pip check
.venv/bin/python -I -m pytest -m integration --require-optional

.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu --only-binary=:all: --require-hashes \
  -r requirements-model-cpu-linux.txt
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --only-binary=:all: --require-hashes -r requirements-ui-linux.txt
.venv/bin/python -m pip check
.venv/bin/python -I -m pytest -m 'not actual_model' --require-optional
```

Install the UI lock after the CPU model lock as documented in the local quickstart. Use an editable install for interactive development and verify `import rag_chatbot; print(rag_chatbot.__file__)` from the intended environment to catch stale package shadowing. Checked-in locks pin official distribution archives included in the recorded installation profiles. Acquisition and execution of model snapshots are separate and use the existing pinned inventory.

For Windows x64 use a fresh `py -3.12 -m venv .venv` and `.venv\Scripts\python.exe`. The build and test locks cover Windows, and `requirements-documents-vector-windows.txt` pins released Windows-compatible wheels. The CI selection is `python -I -m pytest -m "unit and not linux" --require-optional` followed by `python -I -m pytest -m "(integration or security) and not linux" --require-optional` after installing the Windows document and vector lock. The local pretrained CPU generation implementation remains a Linux profile. A wheel resolution or metadata-simulation test provides distinct evidence from an actual Windows execution.

[Linux clean installation record](../evidence/testing-security/clean-install-linux.json) · [Windows execution record](../evidence/testing-security/clean-install-windows.json)
