# Paper Comparison Experiments

This directory contains the experiments used to challenge and contextualize the
primary federated student-teacher model. These folders are **paper evaluation
code**, not part of the reusable model package.

## What is being compared?

| Folder | Variable changed | Main question |
| --- | --- | --- |
| [`direct_federated_xgboost_comparison/`](direct_federated_xgboost_comparison/README.md) | Remove teachers, pseudo-targets, and the full-population student | Is CF-FSD better than one direct federated model on audited rows? |
| [`local_and_centralized_xgboost_comparison/`](local_and_centralized_xgboost_comparison/README.md) | Change the training topology | Does federation beat isolated state models, and how close is it to pooled training? |
| [`training_seed_robustness_analysis/`](training_seed_robustness_analysis/README.md) | Vary XGBoost training seed only | Are the method rankings robust to training randomness? |
| [`teacher_fold_robustness_analysis/`](teacher_fold_robustness_analysis/README.md) | Vary audit-fold assignment only | Does the chosen cross-fit partition drive the CF-FSD result? |

## Shared protocol

All comparisons use the same frozen TaxSyn release, year split, 141 features,
five state clients, operational audit definition, and evaluator-only test truth.
The main comparison uses 2,360 audited training rows with 47 observed positives.
Unless the experiment explicitly varies a seed, XGBoost and audit-fold seeds remain
`20260819`, and tree count and hyperparameters are held fixed.

This control structure matters: a difference is attributed to the method or
randomness source named in the experiment, not to a different dataset, feature set,
label definition, or test population.

## Model glossary

| Name | Meaning |
| --- | --- |
| CF-FSD | Five cross-fitted federated teachers plus one full-population federated student |
| Direct / G_XGB_DIRECT | One federated binary XGBoost model trained only on audited rows |
| Local / L_XGB | Five independent XGBoost models, one per state, with no communication |
| Centralized / C_XGB | One pooled XGBoost reference trained on all audited rows in one process |

The centralized model is a label-regime-matched reference, not an oracle: it does
not use latent labels or unaudited rows.

## Evidence and reproducibility

Each experiment folder contains implementation, frozen configuration, focused
tests, validators or audits, a detailed phase report, and Kaggle packaging helpers.
Compact committed results are indexed in [`../paper_results/`](../paper_results/README.md).
Large models and prediction tables are intentionally excluded from Git.

The scripts retain provenance from the original frozen phase layout. After the
repository was reorganized into descriptive folder names, some multi-phase runners
still refer internally to the old phase paths. The committed numerical evidence is
unchanged, but those path references must be rewired before treating the reorganized
tree as a one-command rerun environment. The individual READMEs identify the role
of each runner and the checks that a rerun must pass.

## Overall conclusion

The evidence is mixed rather than a blanket win. CF-FSD improves AUPRC, top-list
quality, and worst-state AUPRC over Direct across the tested seeds, while Direct
retains better whole-population AUROC and generally better calibration. Both
federated approaches are much more reliable than isolated local models in the
extreme low-positive regime. The size of the CF-FSD advantage changes with both
training and fold seeds, so paper claims should report ranges and trade-offs.
