# Tax-Fraud Federated XGBoost

Research code and frozen evidence for detecting positive tax gaps from selectively
audited synthetic tax records. The repository has one primary reusable model and a
separate set of experiments used to evaluate that model for the paper.

## What is the main contribution?

The reusable contribution is the **federated XGBoost student-teacher pipeline** in
[`federated_xgboost_student_teacher/`](federated_xgboost_student_teacher/README.md).
It trains five cross-fitted federated teachers, uses them to construct leakage-safe
pseudo-targets, and then trains one federated student on the full population.

The other folders are paper evidence. They answer whether the extra student-teacher
stage is useful, whether federation helps compared with isolated state models, and
whether the conclusions survive changes to training and fold seeds.

```text
Selective audited labels
        |
        v
5 balanced audit folds
        |
        v
5 federated teachers (each excludes one fold)
        |
        +--> out-of-fold scores for audited rows
        +--> averaged scores for unaudited rows
                          |
                          v
                 corrected pseudo-targets
                          |
                          v
            1 federated student on all rows
                          |
                          v
             ranked tax-gap risk scores
```

## Repository map

| Path | What it contains | Use it when |
| --- | --- | --- |
| [`federated_xgboost_student_teacher/`](federated_xgboost_student_teacher/README.md) | Primary model, package, runner, tests, and validator | You want to reuse or extend the model |
| [`paper_comparison_experiments/`](paper_comparison_experiments/README.md) | Direct, local, centralized, training-seed, and fold-seed experiments | You want to reproduce or understand the paper comparisons |
| [`paper_results/`](paper_results/README.md) | Frozen summaries and validation evidence | You want the reported numbers without rerunning training |
| [`dataset_information/`](dataset_information/README.md) | Release contract, feature dictionary, and data-generation notes | You need to understand the input data |
| [`research_documentation/`](research_documentation/README.md) | Experiment ledger, audits, decisions, and corrections | You need the research trail and provenance |

## Paper experiment map

| Phase | Model or variable | Question being tested |
| --- | --- | --- |
| B1 | Federated student-teacher (CF-FSD) | Does population distillation work with selective audit labels? |
| B2 | Direct federated XGBoost | Is the student-teacher pipeline better than one federated model trained only on audited rows? |
| B3 | Five local models and one pooled centralized model | Does federation beat isolated state training, and how close is it to pooled training? |
| B3.5 | Five XGBoost training seeds | Are model rankings stable under training randomness? |
| B3.6 | Five audit-fold seeds | Is CF-FSD sensitive to which audited rows enter each teacher fold? |

## Dataset and evaluation protocol

- Synthetic TaxSyn release with 100,000 tax units and 700,000 unit-year rows.
- Five state clients: CA, FL, IL, NY, and TX.
- Train: 2019-2022 (400,000 rows); validation: 2023 (100,000 rows);
  test: 2024-2025 (200,000 rows).
- 141 decision-time features.
- Operational training supervision: 2,360 audited rows with 47 observed positive
  tax-gap findings.
- Primary metric: test AUPRC on evaluator-only latent positive-tax-gap truth.
- Secondary metrics: AUROC, Brier score, top-budget precision/recall/F1,
  tax-gap-dollar capture, and per-state AUPRC.

Latent labels are used for evaluation only. They are not model inputs, training
targets, or tuning labels.

## Headline findings

At the original seed, CF-FSD reached AUPRC **0.4982**, compared with **0.4875**
for Direct federated XGBoost. Across five training seeds, the CF-FSD minus Direct
AUPRC difference was positive in 5/5 runs (mean **+0.0236**), but CF-FSD had lower
AUROC in 5/5 runs and usually a slightly worse Brier score. Federation clearly
outperformed isolated local training in every state and every tested training
seed. Fold sensitivity was moderate: CF-FSD AUPRC ranged from **0.4932** to
**0.5156** across five fold assignments.

These are synthetic-data results with only 47 observed positive audit labels.
They support directional research conclusions, not production or real-taxpayer
claims.

## Run the reusable model

```bash
cd federated_xgboost_student_teacher
python -m pip install -e ".[dev]"
python scripts/run_student_teacher_training.py \
  --config configs/b1_state5_standard.yaml \
  --out runs/student_teacher_state5
```

`TAXSYN_TABLES` must point to the extracted release tables. Federated training
requires XGBoost compiled with `USE_FEDERATED=True`; the frozen paper runs used
Kaggle Linux and XGBoost 3.1.2.

Large datasets, model binaries, prediction tables, virtual environments, and
temporary Kaggle downloads are intentionally not committed. Compact reports,
manifests, checksums, and validation evidence are kept in Git; large frozen
artifacts should be published as versioned release assets.
