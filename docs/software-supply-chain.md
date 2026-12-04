# Dependency, license and supply-chain verification

The core package has no mandatory runtime distributions. Separate locks describe build/test tooling, document parsers, Linux native vectors, the Linux CPU pretrained runtime, Gradio and security tools. The Windows document/vector lock names the official Windows x64 or universal archives resolved for CPython 3.12.

```sh
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple \
  --only-binary=:all: --require-hashes -r requirements-security-linux.txt
.venv/bin/python -m pip check
.venv/bin/pip-audit -l --progress-spinner off --timeout 10 -f json -o /tmp/rag-dependency-audit.json
.venv/bin/bandit -q -r src scripts -f json -o /tmp/rag-static-audit.json
.venv/bin/python -I scripts/check_repository_security.py --history
.venv/bin/cyclonedx-py environment .venv/bin/python --pyproject pyproject.toml \
  --output-reproducible --validate -o /tmp/rag-bom.json
```

Audit output and interpretation are stored separately. The installed-scope dependency scan records the private project and special Torch CPU version as exceptions. GitHub's authoritative Python ecosystem advisory query supplements Torch with its normalized upstream release version. Absence of a matching advisory is scoped to that database and query. Treat an unavailable advisory source as incomplete evidence.

Static analysis flags local `from_pretrained` calls because it expects a Hub revision argument. These loaders use verified local artifact inventories, `local_files_only=True`, `trust_remote_code=False` and Safetensors where applicable. Record the scanner findings and rationale instead of suppressing the scanner rule globally. Secret scanning runs locally over tracked text and reachable Git objects. It reports rules and paths without emitting values. Historical token revocation remains an owner-controlled action.

The validated CycloneDX SBOM is scoped to the actual clean Linux UI/runtime environment with its installed test tooling. The pretrained model inventory is separate. MIT repository licensing is unchanged. Review upstream MIT, Apache-2.0 and other dependency licenses independently. Registry and corpus usage rights and redistribution obligations are outside the software inventory alone.

[Dependency audit](../evidence/testing-security/dependency-audit.json) · [Static assessment](../evidence/testing-security/static-security-audit.json) · [SBOM](../evidence/testing-security/sbom-linux.cdx.json) · [Model licenses](../evidence/testing-security/model-license-inventory.json)
