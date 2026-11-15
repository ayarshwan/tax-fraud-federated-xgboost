# Direct Federated XGBoost Comparison (Phase B2)

This experiment compares the primary CF-FSD student-teacher pipeline with the
simplest architecture-matched federated baseline: one federated XGBoost model
trained directly on the operationally audited rows.

## Question

Does using five cross-fitted teachers, pseudo-targets, and a full-population student
improve tax-gap ranking enough to justify the added complexity over direct
federated training?

## Compared systems

| System | Training rows | Federated jobs | Target |
| --- | ---: | ---: | --- |
| Direct | 2,360 audited rows | 1 | Observed positive audit finding |
| CF-FSD | 400,000 population rows for the student | 6 | Cross-fitted continuous pseudo-target |

Direct uses the same state clients, 141 features, split, XGBoost hyperparameters,
160 rounds, seed, and clipped inverse audit-selection weights as the teacher model.
The only intended difference is the student-teacher architecture and its use of
unaudited population features.

## Architecture

```text
Audited rows in CA/FL/IL/NY/TX
              |
              v
   one federated binary XGBoost
              |
              v
       future-year risk scores
```

## Code and checks

| Path | Purpose |
| --- | --- |
| `run_direct.py` | Command-line entry point |
| `direct_b2.py` | Direct federated training and output pipeline |
| `direct_config.py` | Strict experiment configuration loader |
| `configs/b2_direct_state5_standard.yaml` | Frozen B2 configuration |
| `validate_direct.py` | Independent run validator |
| `compare_direct_vs_cf_fsd.py` | Paired comparison and bootstrap summaries |
| `compare_repro.py` | Fresh-run reproducibility check |
| `tests/` | Training, configuration, comparison, validation, and Kaggle tests |
| `kaggle/` | Frozen Kaggle packaging and orchestration |
| `provenance/` | Hashes tying B2 to the frozen B1 and B2 code |

The validator checks data identity, split counts, feature count and ordering, state
clients, audit counts, seed, federated XGBoost capability, prediction keys, model
structure, metrics, and artifact completeness. Both recorded fresh runs passed all
12 independent checks and produced identical predictions and metrics.

## Result

| Metric | Direct | CF-FSD | CF-FSD - Direct |
| --- | ---: | ---: | ---: |
| AUPRC | 0.4875 | 0.4982 | +0.0107 |
| AUROC | 0.8260 | 0.7931 | -0.0329 |
| Brier (lower is better) | 0.01922 | 0.01985 | +0.00063 |
| Top-5% F1 | 0.371 | 0.397 | +0.026 |
| Capture at 5% | 0.596 | 0.604 | +0.008 |
| Worst-state AUPRC | 0.4436 | 0.4557 | +0.0121 |

The paired tax-unit bootstrap estimated an AUPRC difference of about `+0.0109`
with a 95% interval `[+0.0056, +0.0166]`. CF-FSD took about 5.1 times the pipeline
time and produced a model set about 2.9 times larger.

## Interpretation

CF-FSD concentrates positive cases better near the top of the ranking, but Direct
orders the full population better and has the lower Brier score. The original-seed
gain is statistically detectable under the test-sample bootstrap but small in
operational terms. This phase alone does not justify the added architecture; the
training-seed experiment is needed to test whether the direction persists.

See [`PHASE_B2_REPORT.md`](PHASE_B2_REPORT.md) for the full protocol, state metrics,
bootstrap intervals, runtime, reproducibility evidence, and limitations. Frozen
compact outputs are in
[`../../paper_results/direct_federated_results/`](../../paper_results/direct_federated_results/README.md).
