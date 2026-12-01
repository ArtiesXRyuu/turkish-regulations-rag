#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_exe="${PYTHON:-python3.12}"
"$python_exe" -I -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "CPython 3.12 is required")'
if [[ -L .venv ]]; then
  printf '%s\n' 'Refusing a linked virtual environment' >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  "$python_exe" -m venv .venv
fi
.venv/bin/python -I -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix else "Expected an isolated Python 3.12 environment")'
.venv/bin/python -m pip --isolated --disable-pip-version-check install --index-url https://pypi.org/simple .
.venv/bin/python -m pip --isolated --disable-pip-version-check check
.venv/bin/python -I -B -m rag_chatbot --help
