# Final Release Checklist & Unresolved Blocker Register

> **Classification:** `EXPLICITLY_LIMITED_PRIVATE_RESEARCH_PROTOTYPE` (`0.9.0.dev0`)
> **Historical Private Research-Prototype Delivery:** PART 12 merged. The current repository is public; public hosting does not close the rights or release gates.
> **Production / Public Release Gate (`v1.0.0` / `PUBLIC`):** **`BLOCKED`** — unresolved product-quality and security blockers remain open and are preserved without lowering thresholds.

---

## 1. Original PART 12 Release Contract (`REL01`–`REL03`)

| Criterion | Original Requirement | Execution Status | Acceptance Status | Rationale |
|---|---|---|---|---|
| **REL01** | Repository scope and secret/data scanning are clean; `PRIVATE` remote visibility is verified | Complete | **PASS** | `check_repository_security.py --history` = `PASS` (`0` findings, `0` prohibited files, `0` protected mutations); `Bandit` high = `0`; `git fsck --full` exit `0`; `gh repo view` confirms `PRIVATE` |
| **REL02** | Actual test evidence, licensing, and credential-revocation status are complete | Complete (audit recorded) | **BLOCKED** | Test evidence (`214` passed + `150` subtests + `2` seccomp) and MIT/`LICENSE-SCOPE.md` provenance are complete, **but `P09-27` historical Hugging Face credential revocation remains unverified outside Git** (a clean repo scan does not prove external token revocation) |
| **REL03** | User authorization for push, merge, and release is respected; stable `v1.0.0` is permitted only when all applicable acceptance conditions have been satisfied | Complete (boundaries enforced) | **BLOCKED** (for stable `v1.0.0` / public release) | Authorized branch commit, push, and single PR respected; no auto-merge, no `v1.0.0` tag, no GitHub Release, no `PUBLIC` change; stable `v1.0.0` remains blocked by unresolved `REL02` and product/security gates |

---

## 2. Definitive Unresolved Blocker Register (Separated by Category)

Machine-readable source: `evidence/part-12-final-delivery/final-release-blocker-register.json`.

### Category A — Research-Prototype Delivery Limitations (Documented & Accepted Within Private Prototype Scope)

| ID | Limitation | Status | Reference |
|---|---|---|---|
| `RB-01` | **Turkish zero-lexical-overlap paraphrase (`A2`) verification:** Conservative deterministic verifier scored `1/15` on unseen `A2` paraphrases in PART 10.1d (pre-patch); semantic NLI entailment verification remains open research | Open | `docs/research-evaluation-history.md` |
| `RB-02` | **No post-patch full 100-question benchmark rerun:** Final safety patch (`4eb09bca`) was verified via targeted regression (`214+150+2` tests) and actual-model smoke checks, not a new independent 100q benchmark | Open | `docs/final-safety-patch-part-10-1d.md` |
| `RB-03` | **Residual rule-based prompt-injection limits:** Early adversarial refusal (`UNSAFE_OR_UNBOUNDED_QUESTION`) relies on deterministic Turkish/English override patterns rather than a learned adversarial classifier; `DETERMINISTIC_EXTRACTIVE` mitigates generative attack surface (`0` LLM calls) | Open | `docs/security-and-trust-boundaries.md` |
| `RB-04` | **Physical 32 GB Linux workstation verification pending:** Reproducible commands were verified on remote Linux x86_64 but not yet executed on the user's separate physical workstation | Pending User | `docs/final-workstation-handoff.md` |

### Category B — Product-Quality Acceptance Blockers (Blocking Any Product-Grade Claim)

| ID | Blocker | Status | Reference |
|---|---|---|---|
| `RB-05` | **Unmet historical strict-answer correctness objectives:** Pre-patch PART 10.1d unseen strict accuracy was `32/60` (`53.33%`) deterministic and `34/60` (`56.67%`) hybrid (below historical `>= 80%` product targets) | Open | `evidence/targeted-remediation-part-10-1d/` |
| `RB-06` | **Unmet historical abstention-precision objectives:** Pre-patch PART 10.1d hybrid safe abstention was `35/40` (`87.50%`); deterministic achieved `37/40` (`92.50%`), while overall abstention precision across `A2` false abstentions remained below product target | Open | `docs/research-evaluation-history.md` |
| `RB-07` | **Unmet historical citation factual-support objectives:** Corrected offline audit distinguished narrow `UNSUPPORTED` (`0.0%`) from contradicted/uncertain/incomplete support; zero narrow `UNSUPPORTED` claims does not establish complete factual safety | Open | `docs/research-evaluation-history.md` |
| `RB-08` | **Historical hybrid CPU latency failure:** `Qwen3-1.7B-GGUF:Q8_0` hybrid mode recorded `p95 = 31.867 s` (PART 10.1d pre-patch) and `p95 = 15.72 s` (PART 10.1b dev), exceeding the `8.0 s` interactive latency budget (`B10B-24 NOT_MET`) | Open | `docs/research-evaluation-history.md` |
| `RB-09` | **Independent human annotation and answer review:** Prepared blinded 100-question review packages (PART 10.1c & PART 10.1d) remain `BLOCKED_NOT_PERFORMED` | Open | `evidence/targeted-remediation-part-10-1d/fresh-validation-eval/fresh-part-10-1d-human-review-package.json` |

### Category C — Production & Public-Release Blockers (Hard Gates Keeping Release and Public Redistribution `BLOCKED`)

| ID | Blocker | Status | Reference |
|---|---|---|---|
| `RB-10` | **`P09-21` OS-level worker filesystem confinement:** Linux `PR_SET_NO_NEW_PRIVS` + `libseccomp` enforces outbound network denial, but full OS-level filesystem confinement (e.g., Landlock / mount namespaces) is not implemented | Open | `docs/security-release-gate.md`, `docs/runtime-isolation.md` |
| `RB-11` | **`P09-27` historical Hugging Face credential revocation:** External revocation of the historical notebook-era token remains unverified; a clean Git scan does not prove revocation on Hugging Face | Open (Manual User Action) | `docs/security-release-gate.md`, `docs/security-and-trust-boundaries.md` |
| `RB-12` | **Real-document rights, provenance & KVKK/privacy clearance:** Repository contains only synthetic fixtures/corpora; real university regulations and legacy notebook materials require formal copyright, effective-date, and privacy clearance before any institutional or public redistribution | Open | `LICENSE-SCOPE.md`, `docs/data-governance.md` |
| `RB-13` | **Non-loopback deployment & browser CSP hardening:** Gradio UI is strictly loopback-only (`127.0.0.1`, `share=False`); multi-user auth, TLS, reverse-proxy hardening, and strict browser CSP review are outside current scope | Open | `docs/operational-security.md`, `docs/security-release-gate.md` |

---

## 3. Outstanding Verification and Governance Actions

1. **PART 12 delivery:** The PR was merged; subsequent source changes require their own CI review.
2. **Manual `P09-27` Historical Credential-Revocation Verification (Outside Git):**
   - Sign in directly to your Hugging Face account (`https://huggingface.co/settings/tokens`) from your own browser (never share tokens in chat or Git).
   - Confirm that any legacy token previously used during the historical notebook phase has been revoked/deleted and does not appear as active.
   - If you wish to close `P09-27` in a future governance record, record only the revocation confirmation date and non-secret token status (never paste token values).
3. **Optional Physical Linux Workstation Verification (~32 GB RAM):** Follow `docs/final-workstation-handoff.md` to clone/update the repo, verify `.rag-models/` SHA-256 digests, run the deterministic CLI smoke test, and launch the loopback Gradio UI on `127.0.0.1`.
4. **Separate Explicit Authorization Before Any Future Action:** Restore restricted repository access pending rights and credential verification. Keep version `0.9.0.dev0`; do not create a `v1.0.0` tag or GitHub Release unless all Category B and Category C blockers are resolved and separately authorized.
