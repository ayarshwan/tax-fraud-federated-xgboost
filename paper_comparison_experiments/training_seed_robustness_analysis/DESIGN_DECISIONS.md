# Phase B3.5 design decisions (declared BEFORE any seed was run)

## Which operations are seed-controlled (from code and configuration inspection)
| Method | Seeded components | Evidence |
|---|---|---|
| G_XGB_DIRECT (B2) | XGBoost row subsampling (`subsample=0.9`) and per-tree column subsampling (`colsample_bytree=0.9`), controlled by `params["seed"]=cfg.seed` | `pipeline.DEFAULT_PARAMS`; `direct_b2.py` params |
| G_XGB_CF_FSD (B1), 5 teachers + student | (A) the same two XGBoost sampling mechanisms in all 6 federated jobs; (B) **audit-fold assignment**: `balanced_audit_folds(..., seed=cfg.seed)` shuffles positives and negatives with `numpy.random.default_rng(seed)` | `pipeline.py` lines using `cfg.seed` for folds and for `tparams`/`sparams` |
| L_XGB_* and C_XGB (B3) | the same two XGBoost sampling mechanisms (plain `xgboost.train`) | `local_central_b3.py` params |
| All | `tree_method=hist` (deterministic given the sampled rows/columns), `sampling_method` left at default (uniform), `colsample_bylevel=colsample_bynode=1` (no extra sampling) | parameter dict |
Not seeded: data loading, feature construction, client assignment, categorical encoding, metric computation. The paired/clustered bootstrap has its own seed but is a test-sample tool, not training.

## Decision: isolate training randomness
- The experiment seed controls the **XGBoost seed only**. CF-FSD fold assignment stays fixed at `fold_seed = 20260819` for every seed (the value used in B1). Fold-assignment sensitivity is a separate ablation, not mixed in here.
- Consequence: the run with seed 20260819 must reproduce the frozen B1/B2/B3 models byte-for-byte; that is an end-to-end check that only the seed changed.
- Implemented additively (B1's `pipeline.py` is frozen): the B3.5 runner temporarily wraps `taxsyn_fl.pipeline.balanced_audit_folds` so it always receives `seed=fold_seed`.

## Pre-declared seeds
`20260819` (original validated seed), `20260820`, `20260821`, `20260822`, `20260823`. Chosen before any result; all five are reported; no seed is discarded or tuned.

## What the seeds are expected to change
Because `subsample` and `colsample_bytree` are below 1, changing the XGBoost seed changes the sampled rows/columns and therefore the trees. A control (subsample=1, colsample_bytree=1) must show identical models for different seeds; the probe tests both.
