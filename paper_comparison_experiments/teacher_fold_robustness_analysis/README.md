# Teacher-Fold Robustness Analysis (Phase B3.6)

This experiment measures how sensitive CF-FSD is to the assignment of audited rows
to the five cross-fit teacher folds. It changes fold membership while fixing the
XGBoost training seed and every other part of the pipeline.

## Experimental isolation

**Varied:** fold seed: `20260819`, `20260820`, `20260821`, `20260822`, and
`20260823`.

**Fixed:** training seed `20260819`, TaxSyn release, split, features, audit labels,
five folds, balancing algorithm, hyperparameters, 160 teacher/student rounds,
pseudo-target formula, and evaluation.

Direct, Local, and Centralized do not use teacher folds, so they were not retrained.
The Direct seed-`20260819` result is the fixed reference.

## What is tested?

- whether different held-out membership removes CF-FSD's AUPRC advantage;
- whether strict teacher exclusion and OOF score construction hold for every fold;
- whether top-budget metrics are more sensitive than pooled ranking metrics;
- whether training-seed or fold-seed variation is the larger uncertainty source;
- whether the original B1 partition was unusually favorable.

## Code and evidence

| Path | Purpose |
| --- | --- |
| `run_fold_seed.py` | Run CF-FSD for one declared fold seed |
| `b36_config.py` | Enforce the fixed training seed and five declared fold seeds |
| `configs/b36_fold_seeds.yaml` | Pre-declared fold experiment contract |
| `fold_validator.py` | Verify coverage, exclusion, OOF scores, and pseudo-targets |
| `aggregate_b36.py` | Build fold variability and Direct-comparison tables |
| `audit_b36.py` | Verify that fold assignment is the only intended change |
| `tests/` | Runner, validator, aggregation, audit, and Kaggle tests |
| `provenance/` | Hash tying the experiment to the frozen B3.5 evidence |
| [`B36_REPORT.md`](B36_REPORT.md) | Full fold audit, results, and verdict |

Each of the five runs passed the 13-check B1 validator and the 10-check fold
validator. The independent B3.6 audit passed 13/13 checks. The focused B3.6 suite
recorded 55 passing tests, with 19 tracker tests also passing.

The fold audit proves that every one of the 2,360 audited rows appears in exactly
one held-out fold, no audited row is missing or duplicated, teacher `k` excludes
fold `k`, audited base scores come from the excluding teacher, unaudited scores are
the teacher mean, and pseudo-targets reproduce the formula within tolerance.

## Results across five fold assignments

| Metric | Mean ± std | Range |
| --- | ---: | ---: |
| AUPRC | 0.5061 ± 0.0099 | 0.4932-0.5156 |
| AUROC | 0.8076 ± 0.0095 | 0.7931-0.8171 |
| Brier | 0.01993 ± 0.00045 | 0.01925-0.02044 |
| Capture at 1% | 0.366 ± 0.008 | 0.352-0.373 |
| Capture at 5% | 0.606 ± 0.042 | 0.539-0.649 |
| Worst-state AUPRC | 0.4648 ± 0.0102 | 0.4523-0.4750 |

CF-FSD exceeded the fixed Direct reference on AUPRC and worst-state AUPRC in 5/5
fold assignments. It had worse AUROC and Brier in 5/5. Capture at 5% reversed in
one fold and had the largest fold sensitivity.

Training-seed variation was larger for AUPRC and worst-state AUPRC. Fold variation
was larger for AUROC, Brier, capture at 1%, and especially capture at 5%. The
original B1 fold ranked 4/5 on AUPRC, so its headline result was not inflated by an
unusually lucky partition.

## Interpretation

The result is **partially robust**. Fold membership does not remove the AUPRC or
worst-state advantage, but audit-budget capture is not stable. Only one randomness
source is varied at a time; this is not a joint 5 × 5 fold/training-seed grid.

## Rerun note after repository reorganization

The frozen runner and Kaggle tooling retain imports and provenance paths from the
original sibling phase layout, including the shared fixed-fold helper and B1
validator. Those paths must be rewired to the descriptive directories before
`run_fold_seed.py` is used as a standalone rerun command in the reorganized tree.

Frozen summaries are in
[`../../paper_results/teacher_fold_results/`](../../paper_results/teacher_fold_results/README.md).
