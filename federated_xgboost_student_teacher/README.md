# Federated XGBoost Student-Teacher Model

This directory is the **primary reusable model** in the repository. It contains
the five-teacher/one-student CF-FSD pipeline, its Python package, frozen
configuration, tests, and independent output validator. Paper baselines and
robustness comparisons are deliberately kept outside this directory.

## Problem being solved

Each state owns decision-time features for its population, but positive tax-gap
labels are observed only for a small, selectively audited subset. Training one
local model per state is unstable because some clients have very few positives.
Training only on audited rows also leaves most population rows unused.

CF-FSD transfers the scarce audit signal through federated teachers and gives the
full population continuous pseudo-targets. The final student can therefore learn
from population-wide feature distributions without using hidden latent labels.

## Architecture and data flow

1. **Load and validate data.** Build the 141-feature causal panel and enforce the
   release, year-split, key-order, and label-boundary contracts.
2. **Create five balanced audit folds.** Positives are distributed by client before
   negatives so that each held-out fold retains scarce positive examples.
3. **Train five federated teachers.** Teacher `k` trains on audited rows except
   fold `k`, using the observed audit label and clipped inverse-selection weights.
4. **Generate leakage-safe base scores.** An audited row receives a prediction only
   from the teacher that excluded its fold. An unaudited row receives the mean of
   all five teachers.
5. **Construct pseudo-targets.** A small selection-weighted residual correction is
   applied to audited rows; unaudited rows retain the ensemble teacher score. The
   result is clipped to `[0, 1]`.
6. **Train the federated student.** One regression student is trained across all
   400,000 training rows on the continuous pseudo-target.
7. **Evaluate and validate.** The student is scored on future years. Latent truth
   is opened only inside evaluation, never inside training.

```text
State clients
CA   FL   IL   NY   TX
 \    |    |    |   /
  federated teacher x 5
           |
   OOF/ensemble scores
           |
     pseudo-targets
           |
 federated student x 1
           |
 future-year risk ranking
```

## Frozen paper configuration

| Setting | Value |
| --- | --- |
| Clients | 5 states |
| Teachers / audit folds | 5 / 5 |
| Teacher rounds | 160 each |
| Student rounds | 160 |
| Training seed | 20260819 |
| Fold seed | 20260819 |
| Residual-correction strength | `alpha = 0.05` |
| Train / validation / test | 2019-2022 / 2023 / 2024-2025 |

The configuration of record is
[`configs/b1_state5_standard.yaml`](configs/b1_state5_standard.yaml).

## Code map

| Path | Responsibility |
| --- | --- |
| `src/taxsyn_fl/data.py` | Load the release and join features with label channels |
| `src/taxsyn_fl/features.py` | Enforce the decision-time feature contract |
| `src/taxsyn_fl/clients.py` | Assign rows to state clients |
| `src/taxsyn_fl/folds.py` | Build deterministic, client-balanced audit folds |
| `src/taxsyn_fl/federated_xgb.py` | Start and coordinate real federated XGBoost jobs |
| `src/taxsyn_fl/crossfit.py` | Train teachers and assemble OOF/ensemble scores |
| `src/taxsyn_fl/pseudo.py` | Construct corrected pseudo-targets |
| `src/taxsyn_fl/pipeline.py` | Orchestrate the complete teacher-student run |
| `src/taxsyn_fl/metrics.py` | Compute pooled, budget, bootstrap, and state metrics |
| `src/taxsyn_fl/manifest.py` | Record environment, hashes, and artifact provenance |
| `scripts/run_student_teacher_training.py` | Main user-facing training command |
| `tools/validate_outputs.py` | Independently verify a completed run |
| `tests/` | Unit, integration, leakage, runtime, and output tests |
| `kaggle_run/` | Frozen Kaggle packaging and execution helpers |
| `documentation/` | Detailed method, novelty boundary, and experiment history |

## Install and run

```bash
cd federated_xgboost_student_teacher
python -m pip install -e ".[dev]"
```

Set `TAXSYN_TABLES` to the extracted TaxSyn tables directory and run:

```bash
python scripts/run_student_teacher_training.py \
  --config configs/b1_state5_standard.yaml \
  --out runs/student_teacher_state5
```

Federated training requires an XGBoost build whose build information reports
`USE_FEDERATED=True`. Standard Windows wheels commonly omit it. The recorded paper
runs used Kaggle Linux with XGBoost 3.1.2.

## Output contract

A successful output directory records the artifacts needed to audit or reproduce
the result:

- five teacher models and one student model;
- strict OOF teacher scores for audited rows and ensemble scores for unaudited rows;
- audit-fold assignments and pseudo-targets;
- test predictions and pooled, per-state, and audit-budget metrics;
- effective configuration, data contract, environment, stage status, and hashes;
- an independent validation report.

Large model and prediction artifacts are not committed to this repository. Compact
summaries from the two frozen paper runs are in
[`../paper_results/main_student_teacher_results/`](../paper_results/main_student_teacher_results/README.md).

## Tests and what they prove

```bash
python -m pytest -q tests
```

The suite covers:

- feature, encoding, client, and split contracts;
- balanced folds and teacher-fold exclusion;
- strict OOF versus unaudited ensemble score construction;
- pseudo-target formula and clipping;
- federated process lifecycle and failure cleanup;
- full synthetic end-to-end execution;
- metrics, bootstrap, manifests, and output validation;
- Kaggle packaging and reproducibility tooling.

Tests establish software and data-flow correctness. They do not establish external
validity on real data or make the model production-ready.

## Frozen result

The original configuration produced test AUPRC **0.4982**, AUROC **0.7931**, and
Brier **0.01985**. Top-5% precision/recall/F1 were **0.328 / 0.501 / 0.397**,
with tax-gap-dollar capture **0.604**. Two fresh Kaggle sessions produced matching
student predictions and metrics. These values are a B1 result, not a claim that the
method dominates every baseline or metric; the comparison folders document the
trade-offs.

## Reuse boundary

To move the model into another project, copy or package this directory. The core
implementation does not require the paper comparison folders. You still need a
dataset adapter that satisfies the documented release, feature, client, observed
label, and evaluator-label contracts.
