# Direct Federated Results (Phase B2)

This folder stores the frozen comparison between Direct federated XGBoost and the
CF-FSD student-teacher model at the original training and fold seed.

## Headline comparison

| Metric | Direct | CF-FSD | Difference |
| --- | ---: | ---: | ---: |
| AUPRC | 0.4875 | 0.4982 | +0.0107 |
| AUROC | 0.8260 | 0.7931 | -0.0329 |
| Brier | 0.01922 | 0.01985 | +0.00063 |
| Top-5% F1 | 0.371 | 0.397 | +0.026 |
| Capture at 5% | 0.596 | 0.604 | +0.008 |
| Worst-state AUPRC | 0.4436 | 0.4557 | +0.0121 |

Positive differences above are CF-FSD minus Direct; lower is better for Brier.
The result therefore supports a top-ranking AUPRC gain but not an AUROC or
calibration gain.

## Files

| File | Use |
| --- | --- |
| [`PHASE_B2_REPORT.md`](PHASE_B2_REPORT.md) | Full controlled comparison, state metrics, costs, interpretation, and limits |
| `direct_vs_cf_fsd_comparison.csv` | Flat table for paper tables or plotting |
| `direct_vs_cf_fsd_comparison.json` | Exact metrics, differences, bootstrap, and metadata |
| `reproducibility_run1_vs_run2.json` | Artifact-by-artifact comparison of two Direct runs |
| `comparison/` | Duplicated comparison outputs in their original generated layout |

## Reproducibility

The two Direct sessions produced a byte-identical model, identical test predictions,
identical metrics, configuration, data contract, environment, and model size.
The runtime-only training record differs because durations and session identifiers
are expected to change.

The generating code and test explanation are in
[`../../paper_comparison_experiments/direct_federated_xgboost_comparison/`](../../paper_comparison_experiments/direct_federated_xgboost_comparison/README.md).
