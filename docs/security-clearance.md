# Part 01 security clearance

**CONDITIONAL** for offline Part 02 after separate authorization. Token revocation is user planned and unverified. Publication and credential-dependent work remain blocked. No model, runtime or external document transfer was attempted. Part 01 uses no secret placeholders in copied source. A later authorized integration should use a name such as HF_TOKEN in an environment or secret store reference and keep actual values out of files and logs.

| ID | Risk and source | Part 01 protection and status | Residual risk and later Part | Publication impact |
|---|---|---|---|---|
| R01 | Plaintext Hugging Face credential, deneme9indirme cell 3 | Whole notebook excluded. Revocation unverified. | Revoke and verify out of band before credential or remote publication work. Review in 09/12. | Blocks |
| R02 | FAISS unsafe deserialization, deneme3 cell 4 | Cell and indexes excluded. | Rebuild trusted index in 05. | Blocks unsafe loader/artifacts |
| R03 | Pickle loading, embedder.py | Module and serialized output excluded. | Use safe rebuilt state in 05/09. | Blocks unsafe loader/artifacts |
| R04 | Unvalidated ZIP extraction, KKU notebook cell 3 | Alternative notebook excluded. | Bounded ingestion in 04/09. | Blocks unsafe upload workflow |
| R05 | Public Gradio sharing, deneme5/6/8 cells 7/8/7 | UI cells excluded. | Local default and access controls in 08. | Blocks public tunnel |
| R06 | Hardcoded Drive paths, deneme3 cell 1 | Setup excluded. | Externalize roots in 02/04. | Review before release |
| R07 | Corpus redistribution rights, Stage 02 audit §7 | Real corpus excluded. | Verify rights in 04/12. | Blocks corpus distribution |
| R08 | Personal data in metadata, forms and logs, Stage 02 audit §9 | Outputs, metadata, forms and logs excluded. | Review privacy in 04/09/12. | Blocks unreviewed data |
| R09 | External access, Drive and model fetches, deneme3 cells 1/5 and download notebooks | Network-capable setup and model code excluded. | Explicit provider and privacy boundaries in 07/08. | Blocks unreviewed external use |
| R10 | Prompt injection, deneme3 cell 6 | Prompt kept as inert evidence only. | Grounding and adversarial tests in 07/09. | Blocks unvalidated production use |
| R11 | Untrusted model code or weights, deneme3 cell 5 and model caches | Loader and model files excluded. Actual compromise unverified. | Verify revision, license and artifact provenance in 07/09. | Blocks unreviewed artifacts |
| R12 | Supply chain, deneme3 cell 0 and archived environments | Shell setup, third-party code and virtual environments excluded. | Resolve and audit dependencies in 02/09/12. | Blocks unreviewed release |

Other excluded cells in deneme3 are cell 7 (historical query invocation) and cell 8 (UI startup). The three selected cells exist as UTF-8 text for review.
