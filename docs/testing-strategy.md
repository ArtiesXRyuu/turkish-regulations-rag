# Test strategy and traceability

Pytest discovers the historical unittest classes and the new defensive boundary tests. The inventory records the 113 initial identifiers, including the 110 PART 08 executions and three previously unavailable models. Existing test classes remain runnable with unittest. The Pytest importlib mode disambiguates identically named files in different suites, and the unit-helper path supports the existing fixture imports.

| Profile | Command | Dependencies |
|---|---|---|
| Core | `python -I -m pytest -m unit --require-optional` | Test lock and core package |
| Documents and vectors | `python -I -m pytest -m integration --require-optional` | Optional document parsers and native FAISS |
| Defensive tests | `python -I -m pytest -m security --require-optional` | Linux libseccomp for the enforced worker test |
| Local UI | `python -I -m pytest -m e2e --require-optional` | Hash-locked UI and document dependencies |
| Actual models | `python -I -m pytest --actual-model tests/model_runtime` | Reviewed local snapshots and CPU runtime |
| Full model-free coverage | `python -I -m pytest -m 'not actual_model' --require-optional --cov --cov-report=term --cov-report=json` | Appropriate optional profiles |

`--actual-model` enables only execution of selected tests. It does not acquire weights. Keep the BERT and generation descriptors in `.rag-models`. The historical tests also support `RAG_PART_06_8_MODEL_ROOT` for an authorized, verified temporary set. Run the largest optional snapshot sequentially according to available RAM and disk.

Model-free coverage includes branch metrics and all package modules. Overall coverage reflects cold/native and platform-specific paths. Review the per-module report alongside observed deterministic and actual-runtime assertions. Tests distinguish precise source attribution from legal completeness. The historical uncertainty about authorities, exceptions and scope remains a limitation of the prototype.

[Test inventory](../evidence/testing-security/test-inventory.json) · [Coverage](../evidence/testing-security/coverage-summary.json) · [Final regression](../evidence/testing-security/regression-test-summary.json)
