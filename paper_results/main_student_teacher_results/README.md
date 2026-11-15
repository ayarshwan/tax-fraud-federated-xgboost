# Main Student-Teacher Results (Phase B1)

This folder stores compact evidence for the primary five-teacher/one-student CF-FSD
experiment. `run1/` and `run2/` are fresh Kaggle sessions executed with the same
frozen configuration.

## Headline result

| Metric | Value |
| --- | ---: |
| Validation AUPRC | 0.4924 |
| Test AUPRC | 0.4982 |
| Test AUROC | 0.7931 |
| Test Brier | 0.01985 |
| Top-1% precision / recall / F1 | 1.000 / 0.303 / 0.465 |
| Top-5% precision / recall / F1 | 0.328 / 0.501 / 0.397 |
| Tax-gap capture at 1% / 5% | 0.369 / 0.604 |
| Mean / worst-state AUPRC | 0.5075 / 0.4557 |

Per-state AUPRC was CA `0.4573`, FL `0.5054`, IL `0.5697`, NY `0.4557`, and
TX `0.5493`.

## What each run directory contains

| File | Meaning |
| --- | --- |
| `SUMMARY.json` | Stage-by-stage PASS/FAIL status and runtime |
| `metrics.json` | Validation, pooled test, top-budget, capture, and state metrics |
| `validation_report.json` | Thirteen independent data-flow and output checks |
| `teachers.json` | Teacher fold identity, training counts, and artifacts |
| `run_config.yaml` / `run_config.json` | Effective frozen configuration |
| `data_contract.json` | Release, rows, features, clients, and split contract |
| `environment.json` | Python, platform, package, and XGBoost build information |
| `run_manifest.json` | Artifact hashes and provenance |
| `stage_status.json` | Detailed orchestration stages |

Large model and prediction files referenced by the manifests are not committed.

## Validation evidence

The recorded run suite passed **92 tests with 1 skipped** in the Kaggle environment.
The independent output validator passed all 13 checks, including:

- 400,000 aligned unique training rows;
- exactly 2,360 operational audited rows;
- strict OOF scoring for every audited row;
- each teacher excluding its own fold;
- pseudo-target recomputation and bounds;
- no latent columns among the 141 predictors;
- five teacher models and one student model;
- 200,000 test predictions; and
- exact model reproduction of stored teacher and student scores.

Both fresh sessions produced the same final student predictions and metrics. Runtime
metadata such as process IDs and durations is allowed to differ.

## How this result should be used

This is the primary-method result, not a standalone proof of superiority. Read it
with the B2/B3 comparisons and B3.5/B3.6 robustness analyses. The implementation
and architectural explanation are in
[`../../federated_xgboost_student_teacher/`](../../federated_xgboost_student_teacher/README.md).
