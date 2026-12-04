# PART 07 grounded generation evaluation

## Reproduction

Run from the repository root after installing the optional CPU and document requirements and verifying the BERT and Qwen3 snapshots. The command reads synthetic fixtures only. Keep the original final-control evidence as a record of a single frozen run.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src
timeout 140 .venv/bin/python -B scripts/evaluate_part_07.py pilot
timeout 220 .venv/bin/python -B scripts/evaluate_part_07.py development
timeout 310 .venv/bin/python -B scripts/evaluate_part_07.py legacy
timeout 310 .venv/bin/python -B scripts/evaluate_part_07.py part-06.6
timeout 310 .venv/bin/python -B scripts/evaluate_part_07.py part-06.7
timeout 310 .venv/bin/python -B scripts/evaluate_part_07.py part-06.8
timeout 290 .venv/bin/python -B scripts/evaluate_part_07.py fresh
```

The pilot evidence captures the pre-final prompt and support implementation used for selection. Repeating the pilot command with the final version uses the improved prompt. The historical diagnostic results were also captured before the final effective-status cue and telemetry changes. The final development and frozen runs use the shipped profile. The frozen control binds the question set, synthetic input, rubric, prompt, implementation and configurations to SHA-256. Gold labels are graded after the request returns. An independent human reviewer did not validate the synthetic labels.

```sh
.venv/bin/python -I -B -m unittest discover -s tests/unit
.venv/bin/python -I -B -m unittest discover -s tests/integration
.venv/bin/python -I -B -m unittest discover -s tests/model_runtime -p test_pretrained_snapshots.py -k bert
.venv/bin/python -I -B -m unittest discover -s tests/model_runtime -p test_local_generation.py
```

The first two suites require no model weights. Native FAISS tests use the project's optional CPU vector dependency. Run the full historical model-runtime file only in an environment that already has the verified Qwen embedding, BGE and mDeBERTa snapshots in addition to BERT.

## Outcomes

| Set | Historical PART 06.8 structural span containment | PART 07 end-to-end supported answers | Safe negative abstentions in PART 07 |
|---|---:|---:|---:|
| Development | 25/30 | 24/28 after role adjudication | 6/6 after role adjudication |
| Earlier control | 9/11 | 8/11 | 7/7 |
| PART 06.6 control | 17/19 | 16/19 | 7/7 |
| PART 06.7 control | 8/26 | 7/26 | 10/10 |
| PART 06.8 control | 31/40 | 30/40 | 20/20 |
| New generation control | Not measured | 23/24 | 12/12 |

Span containment and final answer correctness have separate rubrics. With original development labels the new verified citations contain the requested spans for 24 of 30 cases. The question file and original labels remain untouched. In tr-04 and tr-12 the retrieved text does not establish the requested applicant or trainee role. Both yield controlled abstention. Historical controls are diagnostic data. The nine PART 06.8 false abstentions persisted in the recorded diagnostic and one additional historical case abstained after generation.

On the matched development set, the legacy extractive test double returned zero rubric-correct answers, the conservative real model returned 23, and the recovery real model returned 24. The measured difference is one additional supported answer while retaining all adjudicated negatives. The optional NLI ablation was not rerun because the historical working-day/calendar-day failure makes that verifier unsuitable as a source of independent authority. [Matched ablation](../evidence/generation/generation-ablation.json) · [Historical diagnostics](../evidence/generation/historical-quality-remediation.json)

The new frozen run had 25 successful structured generation invocations, 24/24 supported final citations and zero observed unsupported rendered factual claims. The remaining answerable failure involved identifying a role as the recipient of an assigned task. A two-source question returned both expected propositions. All negative scenarios matched their prescribed status, including outdated, future, uncertain, contradictory and injected material. Rejected model candidates and final rendered statements are different denominators. [Frozen results](../evidence/generation/frozen-control-results.json) · [Frozen rubric](../data/evaluation/part-07/labels.json)

The measured CPU run yielded a 4.58 s Qwen load and 3.57 s BERT load. The 25 inference calls had a 2.45 s generation median and 3.08 s p95, 1.09 s median time to first token, 7.34 median output tokens per second and 1,972 MiB peak model-worker RSS. The 36 total requests had a 2.47 s median and 3.16 s p95. The p95 budget of 8 s and load budget of 15 s were fixed before the final run. [Latency and footprint](../evidence/generation/latency-resource-results.json)

## Acceptance

G01, G02 and G03 passed their synthetic and actual-runtime contracts. PART 08 readiness is conditional. Historical coverage and comprehensive qualifier handling remain incomplete. Three previously run optional model contracts could not be rerun without their snapshots. The historical token revocation remains unverified and the worker uses application-level controls and process isolation. The interface is suitable for research integration under the synthetic policy. [Acceptance matrix](../evidence/generation/acceptance-matrix.json) · [Regression summary](../evidence/generation/regression-test-summary.json)
