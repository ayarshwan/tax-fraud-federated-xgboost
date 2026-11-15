# Training-Seed Robustness Analysis (Phase B3.5)

This experiment measures how much the paper conclusions depend on XGBoost training
randomness. It repeats Direct, CF-FSD, Local, and Centralized training with five
pre-declared seeds while keeping the audit folds and every other input fixed.

## Experimental isolation

**Varied:** XGBoost training seed: `20260819`, `20260820`, `20260821`, `20260822`,
and `20260823`.

**Fixed:** TaxSyn release, years, features, clients, audit rows and labels,
hyperparameters, number of rounds, pseudo-target formula, evaluation protocol, and
CF-FSD fold seed `20260819`.

Holding the fold seed fixed separates training noise from the question addressed
by Phase B3.6, where only fold membership changes.

## What is tested?

- whether CF-FSD stays above Direct on AUPRC and top-budget measures;
- whether Direct stays above CF-FSD on AUROC and calibration;
- whether federation continues to beat Local in every state;
- whether Direct and Centralized have a stable ordering;
- whether state-disparity conclusions change across seeds;
- how seed variability compares with the size of method differences.

## Code and evidence

| Path | Purpose |
| --- | --- |
| `run_seed.py` | Run selected methods for one declared seed and record status |
| `fixed_folds.py` | Keep the CF-FSD audit partition fixed while training seed changes |
| `b35_config.py` | Validate the declared seed set and referenced configurations |
| `configs/b35_seeds.yaml` | Pre-declared seed and method contract |
| `aggregate_b35.py` | Build cross-seed metric and paired-difference tables |
| `audit_b35.py` | Verify that only the intended seed changes |
| `seed_sensitivity.py` | Seed-level sensitivity calculations |
| `tests/` | Config, runner, aggregation, audit, and Kaggle tests |
| `provenance/` | Frozen B3 and B3.5 hashes |
| [`B35_REPORT.md`](B35_REPORT.md) | Full experiment report and interpretation |

All 15 method-runs (three model groups across five seeds) completed and validated.
The audit checks confirm the declared seeds, fixed folds, shared data and feature
contracts, model differences across seeds, and consistency of the aggregated files.

## Results across five seeds

| System | AUPRC mean ± std | AUROC mean ± std | Brier mean ± std |
| --- | ---: | ---: | ---: |
| Direct | 0.4800 ± 0.0060 | 0.8272 ± 0.0019 | 0.01950 ± 0.00034 |
| CF-FSD | 0.5036 ± 0.0157 | 0.8051 ± 0.0082 | 0.01990 ± 0.00032 |
| Centralized | 0.4787 ± 0.0091 | 0.8285 ± 0.0026 | 0.01986 ± 0.00037 |

CF-FSD minus Direct AUPRC averaged **+0.0236** and was positive in 5/5 seeds.
Worst-state AUPRC improved by **+0.0283** on average, also 5/5. Direct had higher
AUROC in 5/5, and lower Brier in 4/5. Both federated methods beat Local in every
state and seed. Direct versus Centralized AUPRC was mixed, 3/5 versus 2/5.

## Interpretation

The directional ranking claims are **partially robust**. CF-FSD's AUPRC,
top-of-list, capture, and worst-state advantages persisted, while Direct's AUROC
advantage persisted. The effect size was not stable: the paired AUPRC difference
ranged from `+0.0019` to `+0.0364`. State-dispersion rankings and Direct versus
Centralized changed across seeds, so they should not be presented as single-seed
conclusions.

This is descriptive evidence from five seeds, not a significance test. Test-sample
bootstrap uncertainty and training-seed variability answer different questions.

## Rerun note after repository reorganization

The frozen runner was written when B1, B2, B3, and B3.5 were sibling phase folders.
Its imports, validator lookup, provenance lookup, and YAML config paths still encode
that original layout. The committed results remain valid, but the paths must be
rewired to the descriptive directories in this repository before using
`run_seed.py` as a standalone rerun command.

Frozen summaries are in
[`../../paper_results/training_seed_results/`](../../paper_results/training_seed_results/README.md).
