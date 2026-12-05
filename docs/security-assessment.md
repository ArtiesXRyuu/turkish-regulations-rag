# PART 09 security assessment

The assessment covers approved synthetic inputs, local model execution, trusted source and artifact integrity, and a single-user loopback UI. The targeted contracts exercise bounded archives and XML, local descriptor reads, immutable model inventory, document eligibility, native index integrity, independent claim verification, source renderers, queue admission and lifecycle. Security tests use local synthetic inputs and do not exercise external services as targets.

## Verified changes

- Linux file reads walk directory descriptors without following links. A regular-file and size check applies to the descriptor that will actually be read. The portable path verifies identity against the opened file and rejects observed reparse point metadata.
- Verified BERT, Qwen embedding, BGE and Qwen generation use reviewed exact auxiliary file sets as well as pinned weights. A new regression changes a small auxiliary file while preserving its size and confirms a digest failure.
- Request routing rejects ambiguous duplicate JSON fields and selected duplicate headers. Queue streams now require a canonical session parameter before forwarding. The existing shared queue, plain-text answers and source-card escaping remain in place.
- The optional Linux policy denies network operations inside the generation worker. Loopback service hosting and the original application-only mode remain available. See [runtime isolation](runtime-isolation.md).

## Browser and residual risks

On the running UI, removing `unsafe-eval` in the browser blocked component initialization. Removing `unsafe-inline` from the script directive generated browser policy errors even though the title rendered. The tested policy retains both script concessions for the pinned Gradio build. The remaining resource directives restrict styles, connections, images and fonts to their configured local/data scopes. Objects and framing are forbidden. Source and answer checks operate independently of CSP.

The documented research scope still assumes a trusted local operator, trusted model/runtime files and a synthetic corpus. The historical token revocation requires an account-owner check. Filesystem confinement remains unresolved. Historical legal coverage failures, synthetic test scope and package-advisory uncertainty carry into any release assessment.

[Findings and remediation register](../evidence/testing-security/security-findings.json) · [CSP assessment](../evidence/testing-security/csp-assessment.json) · [Release gate](security-release-gate.md)
