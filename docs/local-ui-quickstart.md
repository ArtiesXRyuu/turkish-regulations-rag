# Local Gradio research interface

> These instructions document the earlier PART 08 UI profiles. For the preferred current `DETERMINISTIC_EXTRACTIVE` demonstration, use the [README quick start](../README.md#4-quick-start-local-cpu-demonstration) or [installation guide](installation.md).

Use CPython 3.12 from the repository root. Install the document, vector and CPU model profiles as appropriate for the demonstration. The optional Gradio profile is independently hash-locked for Linux x86_64. Install it last so its compatible `tomlkit` pin takes precedence over the historical CPU-only lock.

```sh
.venv/bin/python -m pip --isolated install --only-binary=:all: --require-hashes \
  --index-url https://pypi.org/simple -r requirements-ui-linux.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pip check
.venv/bin/python -I -c 'import rag_chatbot; print(rag_chatbot.__file__)'
```

The editable package should import from this checkout. If an older wheel in the same virtual environment shadows it, remove that old project installation from the virtual environment and reinstall the editable project. Keep the optional CPU package locks unchanged.

Before real operation, use the verified acquisition commands in [model acquisition](model-acquisition.md) if an approved snapshot is missing. The UI requires the existing Turkish BERT and Qwen3-0.6B descriptors. Setup accesses official package and model hosts. Interactive startup only reads already downloaded artifacts.

```sh
# Optional synthetic test-double mode. No pretrained models or native FAISS required.
.venv/bin/python -m rag_chatbot serve --mode TEST_DOUBLE --allow-undated-fixtures

# Actual local CPU inference with pinned BERT, FAISS and Qwen3.
.venv/bin/python -m rag_chatbot serve --mode LOCAL_PRETRAINED --allow-undated-fixtures
```

Open `http://127.0.0.1:7860` on the machine hosting the application. The application only listens on loopback. Use `--port 7862` if the default port is occupied. `GET /healthz` separates a live server from an unavailable index or model. An undated fixture can only be used with explicit startup permission. The synthetic warning and effective-status caveat remain visible.

Choose a synthetic example or enter a Turkish question and select **Soru sor** or press Shift+Enter. Each final citation ID corresponds to an exact validated source excerpt. Cards show projected source type, article, subsection, source location and version when the registry has those values. **Temizle** removes the current question, answer, status and sources. Stop with Ctrl+C.

```sh
.venv/bin/python -B scripts/check_part_08_ui.py --port 7860
python -B scripts/check_part_08_browser.py --port 7860 --output-dir /tmp/rag-ui-screenshots
.venv/bin/python -I -B -m unittest discover -s tests/ui
```

The browser script uses an optional existing Playwright and Chromium test runtime. It opens the loopback user interface at three widths, exercises button and keyboard events, checks tab isolation and saves actual screenshots. See [integration and operational architecture](gradio-architecture.md) and [troubleshooting](troubleshooting.md).
