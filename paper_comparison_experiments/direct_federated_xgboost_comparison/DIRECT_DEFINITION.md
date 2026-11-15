# Phase B2: what "Direct FedXGBoost" means (reconstructed from the historical code)

Source of truth: `fl/src/taxsyn_fl/direct.py::run_direct` and `fl/scripts/01_direct_fedxgb.py`
(identical at historical commit `2950f47` and in `tax-fraud-fl-security-framework@45bfd26`).
`direct.py` is **unchanged** in the Phase B1 branch (`git status` shows no modification).

| Question | Answer in `run_direct` |
|---|---|
| 1. Training records | Training-year rows (2019-2022) where `operational_audit_mask` is true: `audit_selected` and selection channel not containing `research` or `random`. 2,360 rows in release v21. **Audited rows only.** |
| 2. Labels | `observed_positive_gap = 1[observed_tax_gap_amount > 0]` (47 positives of 2,360). The evaluator-only latent label is never used for training. |
| 3. Sample weights | `w = 1 / clip(operational_selection_probability, 1e-6, 1)`, then capped at the 97.5th percentile **of the whole audited set**. No `panel_weight` in training. |
| 4. Objective | `binary:logistic`, `scale_pos_weight = 1.0`, `tree_method=hist`, `max_depth=6`, `eta=0.05`, `subsample=0.9`, `colsample_bytree=0.9`, `min_child_weight=2`, `lambda=1`, `nthread=2`, `seed=20260819` (`pipeline.DEFAULT_PARAMS`). |
| 5. Audited only? | Yes. Unaudited rows (397,640) are never seen by Direct. |
| 6. Worker launch | One federated job over the five `state5` clients (CA, FL, IL, NY, TX), `world=5`. Historically via `mp.Process` (fork); in Phase B2 via the repaired fresh-process runtime `taxsyn_fl.federated_xgb.train_federated_job`. |
| 7. Saved artifact | `direct.json` (XGBoost JSON booster), plus `test_predictions.parquet`, `metrics.json`. |
| 8. Boosting rounds | 160 (CLI default for state5). |
| 9. Evaluation | Latent positive gap on 2024-2025 test rows, weighted by `panel_weight`; per-client AUPRC; capture of `true_tax_gap_amount` at 1% and 5%. |

## What is identical to CF-FSD (Phase B1) and what differs

Identical: release, `state5` clients, chronological split, 141-feature contract and causal history, categorical encoding fitted on train,
operational-audit definition, XGBoost hyper-parameters, seed, 160 rounds, evaluation set and metrics, federated runtime.

Different by design (this is the treatment being tested):

| | Direct (G_XGB_DIRECT) | CF-FSD (G_XGB_CF_FSD) |
|---|---|---|
| Training rows | 2,360 audited rows | 400,000 rows (all) |
| Target | observed 0/1 audit outcome | teacher-derived pseudo-target in [0,1] |
| Objective | `binary:logistic` | `reg:squarederror` |
| Weights | clipped inverse selection probability (over all audits) | `panel_weight` (student); teachers use clipped IPW per fold |
| Federated jobs | 1 | 5 teachers + 1 student |

## Ambiguities found

None that change semantics. Two points are recorded, not changed:

1. Direct trains with inverse-selection-probability weights and no `panel_weight`; the brief's "same panel weighting where applicable" is
   therefore interpreted as: panel weights are used for **evaluation** (identical for both methods), and each method keeps its own historical
   training weights. Changing Direct's training weights would alter the baseline definition.
2. The historical `run_direct` reports per-client AUPRC through the older `client_auprc`; Phase B2 uses the Phase B1 `client_report`
   (same per-client AUPRC, plus AUROC/Brier/capture) so both methods are scored by the same function.
