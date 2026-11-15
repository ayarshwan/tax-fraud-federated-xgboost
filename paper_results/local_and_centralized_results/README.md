# Local and Centralized Results (Phase B3)

This folder stores the four-way topology comparison: isolated Local models, Direct
federated XGBoost, CF-FSD, and a pooled Centralized reference.

## Main finding

| System | Scope | AUPRC | Mean-state AUPRC | Worst-state AUPRC |
| --- | --- | ---: | ---: | ---: |
| Local (five own-state models) | Own-state aggregate | — | 0.2778 | 0.0472 |
| Direct | Pooled test | 0.4875 | 0.4957 | 0.4436 |
| CF-FSD | Pooled test | 0.4982 | 0.5075 | 0.4557 |
| Centralized | Pooled test | 0.4921 | 0.5030 | 0.4357 |

The Local aggregate does not have a single pooled score because it is a collection
of five independently trained and evaluated own-state models. Its state AUPRCs were
CA `0.3374`, FL `0.2171`, IL `0.3384`, NY `0.0472`, and TX `0.4490`.

The conclusion is strong for topology: both federated systems outperform isolated
Local learning in every state under scarce positives. Direct and Centralized are
close, so federation itself preserves most of the pooled reference performance.

## Files

| File | Use |
| --- | --- |
| [`PHASE_B3_REPORT.md`](PHASE_B3_REPORT.md) | Full experiment design, runtimes, results, and limitations |
| `comparison/b3_all_models.csv` | One table covering Local, Direct, CF-FSD, and Centralized |
| `comparison/b3_per_state.csv` | Per-state metrics for the shared models |
| `comparison/b3_cross_state_matrix.csv` | How each Local model scores every state, used to inspect transfer failure |
| `comparison/b3_gap_analysis.csv` | Method gaps used in paper interpretation |
| `comparison/b3_comparison.json` | Exact machine-readable comparison |
| `local_validation_runA.json` / `local_validation_runB.json` | Independent validation for both fresh runs |
| `reproducibility_runA_vs_runB.json` | Artifact and metric reproducibility evidence |

The generating code and test explanation are in
[`../../paper_comparison_experiments/local_and_centralized_xgboost_comparison/`](../../paper_comparison_experiments/local_and_centralized_xgboost_comparison/README.md).
