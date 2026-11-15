# Method specification — CF-FSD (working name)

## Problem

Horizontal cross-silo federation. Natural clients are states; the hard stress setting splits each state into five deterministic persistent pseudo-offices. All clients share the same feature schema and own disjoint tax units.

The learner sees decision-time covariates for essentially the whole population but only observes labels through selective audits. The evaluator alone has complete latent truth.

## Stage A — causal-history features

Use the paper `FULL54` feature contract, one-year lag features, monetary deltas, and `history_length`. No targets or prior audit outcomes enter history.

## Stage B — high-precision operational label

Primary observed target for positive-tax-gap incidence:

`observed_positive_gap = 1[observed_tax_gap_amount > 0]`.

The late-session analysis found the operational monetary-positive findings used in the gate were all aligned with latent positive tax gap, while generic `observed_issue_detected` mixes monetary and non-monetary issues and gave substantially lower downstream AUPRC.

## Stage C — client-balanced cross-fit folds

Create K=5 folds using only observed audit labels and client IDs. Scarce positive findings are spread across folds within each client before negatives are balanced. This reduces the chance that a tiny client's positive supervision vanishes from several teacher folds.

## Stage D — federated teachers

For each fold j, train an actual horizontal FedXGBoost teacher on audited records excluding fold j. Audit training uses clipped inverse operational-selection weights.

For audited row i in fold j, its teacher score is strict out-of-fold: `m_i = f^{-j}(x_i)`.

For an unaudited row, use the average of the K teacher predictions: `m_i = mean_j f^{-j}(x_i)`.

This preserves cross-state support. A leave-entire-state-out teacher was tested and failed badly due to state distribution shift.

## Stage E — audit anchor / residual correction

Operational default uses a small selection-weighted residual correction on audited rows and leaves unaudited rows at the ensemble teacher score. The implementation exposes `alpha` and clips the target to [0,1].

The 5-state operational default is alpha=0.05 based on observed-audit model selection. Alpha=0.10 is retained as evaluator sensitivity because it produced the best completed latent-test AUPRC in the session ledger.

Important ablation: most of the gain comes from Stage D cross-fitted distillation. The residual correction adds a smaller but measurable gain. Do not describe the entire method as primarily an AIPW/DR estimator.

## Stage F — federated student

Train a global XGBoost regression student through the federated communicator over all population rows using the continuous pseudo-target. The full population therefore contributes split statistics even when a client has no local positive audit findings.

## Why the method survives zero-positive clients

A zero-positive office cannot fit a meaningful local positive-class model, but it can still score its rows with the federated teacher ensemble and contribute feature/pseudo-target histograms to the global student. Rare positive evidence is transferred through the global teachers rather than requiring a positive in every silo.

## Primary evaluation

- AUPRC on evaluator-only latent positive tax gap, 2024–2025.
- AUROC and Brier as secondary discrimination/calibration metrics.
- macro and worst-client AUPRC.
- tax-gap-dollar capture at fixed audit budgets.
- tax-unit-cluster bootstrap CIs for paired model deltas.

Never optimize final hyperparameters directly on latent 2024–2025 truth.
