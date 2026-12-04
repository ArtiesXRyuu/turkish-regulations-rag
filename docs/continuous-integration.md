# Continuous integration

The model-free workflow uses official checkout and setup-python actions pinned to full commits. Linux and Windows profiles use CPython 3.12, hash-locked tooling, explicit runner timeouts and read-only repository permissions. Checkout credentials are not persisted. The workflow never requires a secret for tests, never downloads model weights, and never launches a public service.

The Ubuntu job runs unit, document/FAISS integration, portable security and actual loopback test-double UI contracts. The Windows job runs the portable unit, native vector/document and security selections. Tests requiring verified Linux-specific features are selected explicitly for local exercises. Static checks include JSON and historical provenance validation, redacted secret scanning and a high-severity Bandit gate on Linux. Full findings remain available in the independent audit.

Pull requests to main and pushes to main are normal triggers. A workflow-dispatch option is available to repository maintainers through the standard GitHub Actions interface. No separate model-acquisition job is scheduled. The five real CPU models were verified locally with bounded artifact acquisitions. Runner YAML validation, configuration, actual runs and OS/runtime outcomes are recorded separately.

[CI evidence](../evidence/testing-security/ci-validation.json)
