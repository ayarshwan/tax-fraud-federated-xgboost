# Teacher-Fold Results (Phase B3.6)

This folder contains the five-fold-seed sensitivity analysis for CF-FSD. The
training seed stays fixed, while the audited rows assigned to each held-out teacher
fold change.

## Summary

| Metric | Mean ± std | Minimum | Maximum |
| --- | ---: | ---: | ---: |
| AUPRC | 0.5061 ± 0.0099 | 0.4932 | 0.5156 |
| AUROC | 0.8076 ± 0.0095 | 0.7931 | 0.8171 |
| Brier | 0.01993 ± 0.00045 | 0.01925 | 0.02044 |
| Capture at 1% | 0.366 ± 0.008 | 0.352 | 0.373 |
| Capture at 5% | 0.606 ± 0.042 | 0.539 | 0.649 |
| Worst-state AUPRC | 0.4648 ± 0.0102 | 0.4523 | 0.4750 |

CF-FSD beat the fixed Direct reference on AUPRC and worst-state AUPRC in all five
fold assignments. It lost on AUROC and Brier in all five. Capture at 5% was the most
sensitive metric and reversed for one fold assignment.

## Files

| File | Use |
| --- | --- |
| [`B36_REPORT.md`](B36_REPORT.md) | Full design, fold audit, results, and verdict |
| `fold_seed_results.csv` / `fold_seed_results.json` | One complete metric record per fold seed |
| `fold_variability_summary.csv` | Mean, sample standard deviation, range, and coefficient of variation |
| `fold_composition.csv` | Rows and positives by fold and client |
| `training_vs_fold_variability.csv` | Compare Phase B3.5 and B3.6 uncertainty sources |
| `audit_b36.json` | Thirteen independent experiment-isolation checks |
| `contract_check.json` / `data_check.json` | Release and protocol preflight evidence |
| `folds_status.json` / `stage_status.json` | Per-run and orchestration PASS/FAIL records |
| `code_identity.json` / `environment.json` | Code hashes and runtime identity |
| `comparison/cf_vs_direct_by_fold.csv` | CF-FSD minus fixed Direct by fold seed |
| `comparison/original_fold_position.csv` | Where the original B1 fold ranks among the five |
| `comparison/b36_summary.json` | Consolidated machine-readable conclusions |

The execution stage passed 55 focused tests, all five fold runs, and every output
validator. The fold audit proves full held-out coverage, no overlap, teacher-fold
exclusion, correct OOF/ensemble scoring, and correct pseudo-target construction.

The generating code and test explanation are in
[`../../paper_comparison_experiments/teacher_fold_robustness_analysis/`](../../paper_comparison_experiments/teacher_fold_robustness_analysis/README.md).
