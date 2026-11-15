# Training-Seed Results (Phase B3.5)

This folder contains aggregated evidence from five pre-declared XGBoost training
seeds. Audit-fold membership is fixed, so the variation here represents training
randomness rather than cross-fit partition randomness.

## Summary

| System | AUPRC mean ± std | Mean-state AUPRC | Worst-state AUPRC |
| --- | ---: | ---: | ---: |
| Direct | 0.4800 ± 0.0060 | 0.4889 | 0.4332 |
| CF-FSD | 0.5036 ± 0.0157 | 0.5126 | 0.4616 |
| Centralized | 0.4787 ± 0.0091 | 0.4880 | 0.4285 |

Across paired seeds, CF-FSD minus Direct AUPRC averaged `+0.0236` and was positive
5/5 times. Worst-state AUPRC was also higher 5/5. Direct had higher AUROC 5/5 and
lower Brier 4/5. Direct versus Centralized AUPRC reversed across seeds. Federation
beat every own-state Local model for every state and seed.

## Files

| File | Use |
| --- | --- |
| [`B35_REPORT.md`](B35_REPORT.md) | Full seed protocol, tables, interpretation, and limits |
| `seed_results.csv` / `seed_results.json` | One record per method and seed |
| `summary_statistics.csv` | Mean, sample standard deviation, minimum, and maximum by metric |
| `paired_seed_differences.csv` | Same-seed CF-FSD versus Direct differences |
| `local_federated_seed_stability.csv` | Per-state Local versus federated stability |
| `seed_sensitivity_report.json` | Complete machine-readable analysis |
| `comparison/rank_stability.csv` | Model ordering by seed and metric |
| `comparison/variability_vs_effect.csv` | Training variation relative to method gaps |
| `comparison/paired_vs_centralized.csv` | Direct and CF-FSD versus the pooled reference |
| `comparison/frozen_equivalence.json` | Original-seed equivalence to earlier frozen phases |
| `comparison/seed_status.json` | Run and validation status for the declared seeds |
| `comparison/audit_b35.json` | Independent experiment audit |

Some summary files also appear in `comparison/` because that was the original
generated output layout. They represent the same phase, not a second experiment.

The generating code and test explanation are in
[`../../paper_comparison_experiments/training_seed_robustness_analysis/`](../../paper_comparison_experiments/training_seed_robustness_analysis/README.md).
