# Track B Experiment Log (living research record)

Single record of the Track B (XGBoost) experiments for the tax-fraud federated-learning study.
Source of truth for Methods / Experimental Setup / Results / Discussion / Limitations of the paper.
It indexes validated artifacts; it does not replace them.

## How this file is maintained
- Append or update; never recreate. Sections between `<!-- AUTO:name -->` markers are regenerated from run artifacts by
  `research/analysis/tracker_tool.py refresh` (sources in `tracker_sources.json`). Everything else is hand-written and kept.
- Historical results are never deleted. A wrong earlier statement is left in place and corrected in the **Corrections log** with
  previous claim, new evidence and corrected conclusion.
- Numbers are copied from artifacts (metrics.json, manifests), not from memory. Dry runs and test doubles are never results.
- Phases B1, B2, B3, B3.5 and B3.6 outputs are frozen once recorded (hash manifests in `tax-fraud-fl-security-framework/fl/phase_b2_direct_fedxgb/provenance/`). B3 outputs live in separate folders.

## Overview
<!-- AUTO:overview -->
| Phase | Experiment | Status | Final Artifact | Main Result |
|---|---|---|---|---|
| B1 | CF-FSD Teacher-Student FedXGBoost | PASS | `student.json` (G_XGB_CF_FSD) | AUPRC 0.4982 |
| B2 | Direct FedXGBoost | PASS | `direct.json` (G_XGB_DIRECT) | AUPRC 0.4875 |
| B3 | Local (x5) + Centralized XGBoost references | COMPLETE | `local_*.json`, `centralized.json` | C_XGB AUPRC 0.4921; local own-state AUPRC mean 0.2778 |
| B3.5 | Multi-seed training robustness (5 seeds) | COMPLETE | `phase_b35_outputs/` | AUPRC Direct 0.4800+/-0.0060, CF-FSD 0.5036+/-0.0157 |
| B3.6 | CF-FSD fold-assignment sensitivity (5 fold seeds, training seed fixed) | COMPLETE | `phase_b36_outputs/` | AUPRC CF-FSD 0.5061+/-0.0099 across fold seeds (n=5, sample std) |
<!-- /AUTO:overview -->

## Cross-phase summary (test years 2024-2025, 200,000 records)
<!-- AUTO:crossphase -->
| Model | AUPRC | AUROC | Brier | Cap@1 | Cap@5 | Worst State AUPRC | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| L_XGB_CA (own state only) | 0.3374 | 0.7896 | 0.0244 | 0.373 | 0.523 | n/a | 0.5 s |
| L_XGB_FL (own state only) | 0.2171 | 0.7933 | 0.0281 | 0.096 | 0.478 | n/a | 0.2 s |
| L_XGB_IL (own state only) | 0.3384 | 0.7084 | 0.0252 | 0.374 | 0.573 | n/a | 0.1 s |
| L_XGB_NY (own state only) | 0.0472 | 0.6612 | 0.0293 | 0.015 | 0.059 | n/a | 0.3 s |
| L_XGB_TX (own state only) | 0.4490 | 0.7763 | 0.0193 | 0.343 | 0.594 | n/a | 0.3 s |
| G_XGB_DIRECT | 0.4875 | 0.8260 | 0.0192 | 0.364 | 0.596 | 0.4436 | 51 s |
| G_XGB_CF_FSD | 0.4982 | 0.7931 | 0.0199 | 0.369 | 0.604 | 0.4557 | 262 s |
| C_XGB (reference, not a deployment) | 0.4921 | 0.8310 | 0.0198 | 0.351 | 0.547 | 0.4357 | 0.8 s |
Local rows are evaluated on their own state's test rows only (top-k budgets are fractions of that state's rows); they are not comparable to the pooled rows and no pooled local average is reported. Runtime = pipeline total for global methods, training time for B3 models.

Multi-seed (Phase B3.5, 5 pre-declared XGBoost seeds; mean +/- sample std):

| Model (5 seeds, mean +/- sample std) | AUPRC | AUROC | Brier | Cap@1 | Cap@5 | Worst-state AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| G_XGB_DIRECT | 0.4800 +/- 0.0060 | 0.8272 +/- 0.0019 | 0.01950 +/- 0.00034 | 0.356 +/- 0.007 | 0.588 +/- 0.040 | 0.4332 +/- 0.0076 |
| G_XGB_CF_FSD | 0.5036 +/- 0.0157 | 0.8051 +/- 0.0082 | 0.01990 +/- 0.00032 | 0.364 +/- 0.007 | 0.624 +/- 0.020 | 0.4616 +/- 0.0166 |
| C_XGB | 0.4787 +/- 0.0091 | 0.8285 +/- 0.0026 | 0.01986 +/- 0.00037 | 0.360 +/- 0.009 | 0.564 +/- 0.028 | 0.4285 +/- 0.0060 |
<!-- /AUTO:crossphase -->

## Shared definitions
| Item | Definition |
|---|---|
| Release | `taxsyn_release_v21/shard=000/tables`, `release_id` `release_f5259db6d22eca02`, synthetic population of 100,000 tax units, 2019-2025, states CA/FL/IL/NY/TX |
| Split | train 2019-2022 (400,000 rows), validation 2023 (100,000), test 2024-2025 (200,000), chronological |
| Features | 141 = 54 current-year (`FULL54`) + 54 one-year lags + 32 year-on-year deltas + `history_length`; categorical codes fitted on train; outcome/audit fields barred by `validate_predictors` |
| Operational audit | `audit_selected` and selection channel not matching `research`/`random`; train period: 2,360 rows (CA 744, FL 432, IL 248, NY 395, TX 541) |
| Training label (observed) | `observed_positive_gap = 1[observed_tax_gap_amount > 0]`; 47 positives of 2,360 (CA 16, FL 6, IL 2, NY 11, TX 12) |
| Evaluation target | `latent_positive_gap = 1[true_tax_gap_amount > 0]` (simulator truth, evaluation only, never used in training); test prevalence 3.29% |
| Weights in evaluation | all metrics weighted by `panel_weight` |
| Direct/teacher training weight | `1/clip(operational_selection_probability, 1e-6, 1)` capped at the 97.5th percentile of the training set's weights |
| XGBoost hyper-parameters | `tree_method=hist`, `max_depth=6`, `eta=0.05`, `subsample=0.9`, `colsample_bytree=0.9`, `min_child_weight=2`, `lambda=1`, `nthread=2`, `seed=20260819`, 160 rounds |
| AUPRC / AUROC / Brier | weighted average precision, weighted ROC AUC, weighted mean squared error between score and latent label |
| Top-k metrics | flag the top k% of ranked records (no threshold tuning); precision, recall, F1 weighted; k = 1%, 5% |
| Capture@k | share of total `true_tax_gap_amount` (weighted) found in the top k% |
| State aggregates | mean, worst (minimum), population standard deviation (ddof 0), range of per-state AUPRC |
| Kaggle environment | Ubuntu 24.04.5 LTS, kernel 6.18.48+, Python 3.13.15, XGBoost 3.1.2 (`USE_FEDERATED=True`), 4 CPU cores, ~31 GiB RAM, no GPU |

---

## Phase B1: CF-FSD Teacher-Student Federated XGBoost (COMPLETE, FROZEN)

### Experiment identity
- Phase B1; experiment `cf_fsd_state5_standard`; run date 2026-10-20 (Kaggle kernel `aya320230201/cf-fsd-phase-b1-run`, version 3 = run 1, version 4 = run 2); status **PASS**.
- Question: can five states jointly train one global XGBoost model from scarce, selectively observed audit labels using cross-fitted federated teachers and a federated student, with real federated XGBoost transport and a reproducible runtime?

### Data
- Release `release_f5259db6d22eca02`; 5 states; train/validation/test 400,000 / 100,000 / 200,000; latent positive prevalence train 2.21%, validation 3.19%, test 3.29%.
- Operational audits (train) 2,360, observed positives 47; per state audits/positives CA 744/16, FL 432/6, IL 248/2, NY 395/11, TX 541/12. 141 features.

### Model
- Stage A: 5 federated teachers (`binary:logistic`, 160 rounds), each trained on audited rows excluding one of 5 client-balanced audit folds (about 1,886-1,890 rows each), clipped inverse-selection weights computed per fold.
- Stage B: audited rows take the strict out-of-fold teacher score; unaudited rows (397,640) take the mean of the 5 teachers.
- Stage C: pseudo-target = base score; audited rows corrected by `alpha=0.05` clipped inverse-propensity residual; clipped to [0,1].
- Stage D: federated student (`reg:squarederror`, 160 rounds) over all 400,000 training rows weighted by `panel_weight`. The student is **G_XGB_CF_FSD**.
- Clients: state5. Seed 20260819. Other hyper-parameters as in Shared definitions.

### Runtime / environment
- Kaggle environment as in Shared definitions; 6 federated jobs (5 teachers + 1 student), each 5 workers + tracker started as fresh interpreters by the repaired runtime. Pipeline time 261.7 s (run 1; data 13.8, teachers 172.2, student 72.1) and 245.6 s (run 2).

### Outputs
- Local copy: `kaggle_out/run1_full/b1_run1/run/` and `kaggle_out/run2_full/b1_run2/run/` (Kaggle: `/kaggle/working/b1_run1/run`).
- Model `models/student.json` (1,203,650 bytes, sha256 `a8907fe5ab9d6cdd8486ef5288ce3783d0e427dc35307af4801ce9b7c11b0f1d`); teachers `models/teacher_fold0..4.json`; `teacher_scores.parquet`, `pseudo_targets.parquet`, `test_predictions.parquet`, `metrics.json`, `run_manifest.json`, `environment.json`, `validation_report.json`.
- Code: repository `tax-fraud-fl-security-framework`, `fl/` (branch `phase-b1-cf-fsd`, uncommitted at run time), code dataset `aya320230201/tax-fraud-cf-fsd-phase-b1-code`.

### Results (run 1)
<!-- AUTO:b1_overall -->
| Metric | Value |
|---|---:|
| AUPRC | 0.4982 |
| AUROC | 0.7931 |
| Brier | 0.01985 |
| Top-1% precision / recall / F1 | 1.000 / 0.303 / 0.465 |
| Top-5% precision / recall / F1 | 0.328 / 0.501 / 0.397 |
| Capture@1% | 0.369 |
| Capture@5% | 0.604 |
| Validation AUPRC (2023) | 0.4924 |
<!-- /AUTO:b1_overall -->

### State-level results
<!-- AUTO:b1_states -->
| State | AUPRC | AUROC | Brier | Capture@1% | Capture@5% |
|---|---:|---:|---:|---:|---:|
| CA | 0.4573 | 0.7828 | 0.02047 | 0.493 | 0.622 |
| FL | 0.5054 | 0.7961 | 0.02025 | 0.205 | 0.538 |
| IL | 0.5697 | 0.8125 | 0.01898 | 0.395 | 0.704 |
| NY | 0.4557 | 0.7736 | 0.02108 | 0.380 | 0.533 |
| TX | 0.5493 | 0.8104 | 0.01821 | 0.419 | 0.697 |
| **mean / worst / std / range (AUPRC)** | 0.5075 / 0.4557 / 0.0465 / 0.114 |  |  |  |  |
<!-- /AUTO:b1_states -->

### Reproducibility
- 2 runs in separate Kaggle sessions. `student.json`, `pseudo_targets.parquet`, `teacher_scores.parquet`, `test_predictions.parquet` byte-identical; max absolute prediction difference 0.0; metrics identical.
- `teacher_fold3.json` differs in one scalar (`base_score` 1.8140359E-2 vs 1.8140357E-2, federated reduction order); its predictions are identical. Status: **EXACT_MATCH for the final model and all predictions**.

### Validation checks
- Kaggle stages env, tests, data, smoke, stress, hang, full all PASS. Unit tests 92 passed, 1 skipped (Kaggle). Tiny 2-client federated smoke test PASS. Six back-to-back real federated jobs PASS (about 7.2 s each, zero orphans, ports released).
- 13 independent output checks (artifacts, manifest checksums, key alignment, audit set recomputed from raw tables, out-of-fold rule, teacher fold exclusion, pseudo-target recomputation, bounds, propensity validity, leakage, model artifacts, prediction sanity, models reproduce saved scores) PASS on Kaggle and again locally on both runs (student scores reproduce with max difference 0 on a different OS and XGBoost 3.4.1).

### Interpretation
- The CF-FSD pipeline runs end to end with real federated XGBoost and is reproducible. AUPRC 0.4982 is about 15x the random-ranking level (0.033).
- Results for all five states lie between 0.4557 (NY) and 0.5697 (IL); the weakest states are NY and CA.
- Does **not** show that the teacher-student mechanism is better than Direct FedXGBoost (see B2); does not show generalisation to real tax data.

### Limitations
- Synthetic data; one training seed; 47 observed positives; no hyper-parameter tuning (alpha=0.05, 5 folds, 160 rounds fixed); federation simulated as 5 client processes on one machine over plain (unencrypted) local gRPC; `git_commit` not recorded inside Kaggle manifests (code identity only via code-dataset version).

### Implementation notes and corrections (B1)
- Kernel v1 failed in the tests stage because the folder `fl/kaggle/` shadowed the installed `kaggle` package; renamed `fl/kaggle_run/`. Kernel v2 failed the smoke check because the check required the tracker to exit 0; XGBoost 3.1.2's tracker never exits by itself and is terminated by the runtime after all workers exit 0, which is the expected cleanup (rule corrected; tracker grace cut from 15 s to 3 s).
- See Corrections log for the sequential-job hang explanation.

### Next task (as recorded after B1)
- Direct FedXGBoost under the identical regime (done, Phase B2).

---

## Phase B2: Direct Federated XGBoost (COMPLETE, FROZEN)

### Experiment identity
- Phase B2; experiment `direct_state5_standard`; run date 2026-10-21 (Kaggle kernel `aya320230201/direct-phase-b2-run`, version 1 = run 1, version 2 = run 2); status **PASS**.
- Question: does the CF-FSD teacher-student mechanism add measurable value over Direct FedXGBoost when everything else is held constant?

### Data
- Same release, split, features and operational-audit definition as B1 (contract hashes for feature names, train keys and test keys derived from the frozen B1 outputs and verified in B2 before training). Training uses only the 2,360 audited rows (47 positives); the 397,640 unaudited rows are never used.

### Model
- Historical `run_direct` semantics (reconstructed, see `fl/phase_b2_direct_fedxgb/DIRECT_DEFINITION.md`): one federated XGBoost job over the 5 state clients, `binary:logistic`, observed audit label, clipped inverse-selection weights (97.5th percentile over all audited rows), `scale_pos_weight=1`, 160 rounds, seed 20260819, no `panel_weight` in training. **G_XGB_DIRECT**.

### Runtime / environment
- Kaggle environment as in Shared definitions; 1 federated job (5 workers + tracker, fresh interpreters). Run 1: training 35.0 s, pipeline 51.3 s (data 14.3, predict 1.3). Run 2: training 39.2 s, pipeline 56.0 s.

### Outputs
- Local copy `phase_b2_outputs/run1/run/` and `run2/run/`; model `models/direct.json` (421,785 bytes, sha256 `d2a8048d86a9d2e1c9770d4334cffc9290b007fc341d5604fb05cd69bed5e070`), `test_predictions.parquet`, `direct_training_rows.parquet`, `direct_training.json`, `metrics.json`, `run_manifest.json`, `validation_report.json`, `environment.json`, `code_identity.json`.
- Comparison with B1: `phase_b2_outputs/comparison/`; reproducibility: `phase_b2_outputs/reproducibility_run1_vs_run2.json`; report `phase_b2_outputs/PHASE_B2_REPORT.md`.
- Code: `fl/phase_b2_direct_fedxgb/` (code dataset `aya320230201/tax-fraud-direct-phase-b2-code`).

### Results (run 1)
<!-- AUTO:b2_overall -->
| Metric | Value |
|---|---:|
| AUPRC | 0.4875 |
| AUROC | 0.8260 |
| Brier | 0.01922 |
| Top-1% precision / recall / F1 | 0.994 / 0.311 / 0.473 |
| Top-5% precision / recall / F1 | 0.298 / 0.490 / 0.371 |
| Capture@1% | 0.364 |
| Capture@5% | 0.596 |
| Validation AUPRC (2023) | 0.4788 |
<!-- /AUTO:b2_overall -->

### State-level results
<!-- AUTO:b2_states -->
| State | AUPRC | AUROC | Brier | Capture@1% | Capture@5% |
|---|---:|---:|---:|---:|---:|
| CA | 0.4436 | 0.8153 | 0.02010 | 0.461 | 0.602 |
| FL | 0.4970 | 0.8239 | 0.01944 | 0.211 | 0.564 |
| IL | 0.5518 | 0.8433 | 0.01822 | 0.386 | 0.687 |
| NY | 0.4477 | 0.8191 | 0.02085 | 0.372 | 0.536 |
| TX | 0.5385 | 0.8406 | 0.01714 | 0.429 | 0.681 |
| **mean / worst / std / range (AUPRC)** | 0.4957 / 0.4436 / 0.0447 / 0.108 |  |  |  |  |
<!-- /AUTO:b2_states -->

### Reproducibility
- 2 fresh Kaggle sessions: `direct.json` byte-identical, predictions max abs difference 0.0, metrics identical, config/data contract/environment identical. Verdict **EXACT_MATCH** (only session identity such as job id, port, pids, log paths and durations differed).
- The B2 Direct AUPRC (0.4874697) and capture@1% (0.3638750) equal the historically verified Direct baseline of 2026-08-23 (0.4874697, 0.3638750) on a different runtime, supporting that the baseline definition was reconstructed faithfully.

### Validation checks
- Stages env, tests, data, contract, smoke, full PASS (core tests 92 passed, 1 skipped; B2 tests 41 passed on Kaggle; 42 locally). Independent validator 12/12 on both runs on Kaggle and locally (incl. model reproduces predictions with max difference 0, operational-audit set, labels/weights, leakage, runtime cleanliness).

### Head-to-head with B1 (CF-FSD minus Direct, same test rows)
- AUPRC +0.0107 (+2.2%), paired tax-unit bootstrap 95% CI [+0.0056, +0.0166]; AUROC -0.0329; Brier +0.0006 (worse); top-5% precision +0.030, F1 +0.026; capture@1% +0.0055, @5% +0.0080; mean state AUPRC +0.0118; worst-state AUPRC +0.0121 (CA 0.4436 -> NY 0.4557); state AUPRC std 0.0447 -> 0.0465 and range 0.108 -> 0.114 (wider); capture@5% std +21%. Cost: 6 vs 1 federated jobs, 262 s vs 51 s, 1.20 MB vs 0.42 MB.
- Per-state AUPRC point differences (CF-FSD minus Direct): CA +0.0136, FL +0.0084, IL +0.0179, NY +0.0080, TX +0.0108; per-state paired-bootstrap 95% CIs exclude zero for CA, IL and TX only.

### Interpretation
- CF-FSD gives a small but detectable gain at the top of the ranking (AUPRC, top-5% precision/F1, capture) and loses on AUROC, Brier and disparity. On this evidence alone the gain does not clearly justify about 5x runtime and 6x federated jobs.
- Does **not** show: robustness across training seeds; a benefit on real data; that federation beats isolated or centralized learning (B3).

### Limitations
- One training seed per method (bootstrap measures test-sampling variance only); synthetic data; 47 positive labels; no tuning of either method; no threshold-based overall precision/recall/F1 (top-k metrics used because no threshold may be tuned on evaluator-only labels); Direct trains with inverse-selection weights while CF-FSD's student uses `panel_weight` (each keeps its historical weights).

### Implementation notes and corrections (B2)
- Validator and comparison tool initially compared Brier with float64 casts and failed a 1e-9 tolerance because the runners scored float32 predictions; both now use the stored dtypes. The reproducibility tool initially labelled runs DIFFERENT because `direct_training.json` carries per-session job identity (job id, port, pids, log paths, durations); those keys are now informational-only (rule covered by a test).

### Next task (as recorded after B2)
- Local XGBoost x5 and Centralized XGBoost references on the identical regime, then multi-seed replication (B3).

---

## Phase B3: Local (x5) and Centralized XGBoost references (COMPLETE)

### Experiment identity
- Phase B3; experiment `b3_local_central_state5_standard`; run date 2026-10-21; status **PASS**.
- Kaggle kernel `aya320230201/local-central-phase-b3-run`: version 1 (tag r1) completed but its output was not retrievable (the later version replaced the downloadable output before I fetched it; recorded as a process error, no result taken from it); **Run A = version 2 (tag r2)**, **Run B = version 3 (tag r1b)**, both fresh sessions with identical code.
- Questions: (1) does federation beat isolated local learning; (2) how close do federated models get to a pooled reference; (3) is the extra complexity of CF-FSD justified; (4) is any benefit consistent across states.

### Data
- Same release, split, features, audits and labels as B1/B2. Contract values (including feature-name, train-key and test-key hashes derived from the frozen B1 outputs) were verified before training in the preflight stage and again inside the runner.
- Audited rows / positives per state: CA 744/16, FL 432/6, IL 248/2 (flagged `low_positive_warning`, fewer than 5 positives), NY 395/11, TX 541/12; pooled 2,360/47. State test rows: CA 62,716, FL 36,478, IL 21,233, NY 33,837, TX 45,736.

### Model
- **L_XGB_{CA,FL,IL,NY,TX}**: one independent plain `xgboost.train` model per state, trained only on that state's audited operational rows, `binary:logistic`, 160 rounds, seed 20260819, same hyper-parameters. Weights: `1/clip(pi, 1e-6, 1)` capped at the 97.5th percentile of **that state's own** audited weights (a single institution cannot see other states' weights). No federated communication, no oversampling/SMOTE, no tuning.
- **C_XGB**: one `xgboost.train` model on all 2,360 pooled audited rows, weights identical to Direct (cap over the pooled audited weights), otherwise identical. It is a label-regime-matched pooled reference, **not** an oracle (no latent labels, no unaudited rows) and not a deployment architecture.
- Own-state evaluation budgets (top 1%/5%) are fractions of that state's test rows. No pooled "overall" metric is reported for the set of local models.

### Runtime / environment
- Kaggle environment as in Shared definitions (XGBoost 3.1.2). Single process, no federated jobs. Run A: five local models trained in 1.43 s total (CA 0.53, FL 0.21, IL 0.07, NY 0.29, TX 0.32 s), centralized 0.85 s, pipeline 21.8 s (data 14.5 s, predictions for all six models on 200,000 test rows 2.9 s). Run B: 1.26 s, 0.79 s, 20.7 s.

### Outputs
- Local copies: `phase_b3_outputs/runA/run/` and `phase_b3_outputs/runB/run/`; comparison `phase_b3_outputs/comparison/` (`b3_comparison.json`, `b3_all_models.csv`, `b3_per_state.csv`, `b3_cross_state_matrix.csv`, `b3_gap_analysis.csv`); reproducibility `phase_b3_outputs/reproducibility_runA_vs_runB.json`; report `phase_b3_outputs/PHASE_B3_REPORT.md`.
- Models (sha256 prefix, identical in both runs): `models/local_CA.json` f727b4c2, `local_FL.json` 01722db7, `local_IL.json` edb7b0de, `local_NY.json` a39ac9b8, `local_TX.json` 57142e56, `models/centralized.json` b69f2253 (full hashes in each run's `training_summary.json`). Predictions: `local_scores_test.parquet` (score of every local model on all 200,000 test rows), `centralized_test_predictions.parquet`. Also `training_rows.parquet`, `metrics.json`, `run_manifest.json`, `validation_report.json`.
- Code: `fl/phase_b3_local_centralized_xgb/`; code dataset `aya320230201/tax-fraud-local-central-phase-b3-code` (code digest `9dbf1a98c3991e84ae7d2ce63b9172d306e7a65ddf5d49a75e16b017f09865c3`, 99 files, git HEAD `45bfd26` with uncommitted changes).

### Results (Run A)
<!-- AUTO:b3_results -->
#### Local models (own-state evaluation)

| State | Audited rows / positives | AUPRC | AUROC | Brier | Top-1% P/R/F1 | Top-5% P/R/F1 | Cap@1 | Cap@5 | Low-positive flag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CA | 744 / 16 | 0.3374 | 0.7896 | 0.02442 | 0.700 / 0.245 / 0.363 | 0.225 / 0.371 / 0.280 | 0.373 | 0.523 | no |
| FL | 432 / 6 | 0.2171 | 0.7933 | 0.02808 | 0.465 / 0.142 / 0.217 | 0.213 / 0.346 / 0.264 | 0.096 | 0.478 | no |
| IL | 248 / 2 | 0.3384 | 0.7084 | 0.02520 | 0.852 / 0.292 / 0.434 | 0.266 / 0.409 / 0.322 | 0.374 | 0.573 | yes |
| NY | 395 / 11 | 0.0472 | 0.6612 | 0.02931 | 0.069 / 0.021 / 0.032 | 0.055 / 0.085 / 0.067 | 0.015 | 0.059 | no |
| TX | 541 / 12 | 0.4490 | 0.7763 | 0.01927 | 0.873 / 0.278 / 0.422 | 0.365 / 0.503 / 0.423 | 0.343 | 0.594 | no |

Own-state AUPRC aggregate: mean 0.2778, worst 0.0472, std 0.1367, range 0.402.

#### Cross-state AUPRC matrix (rows: training state; columns: test state; diagonal = own-state)

| train \ test | CA | FL | IL | NY | TX |
|---|---:|---:|---:|---:|---:|
| CA | 0.3374 | 0.3539 | 0.3916 | 0.3646 | 0.3642 |
| FL | 0.1771 | 0.2171 | 0.2069 | 0.2090 | 0.2088 |
| IL | 0.2916 | 0.2822 | 0.3384 | 0.3393 | 0.3127 |
| NY | 0.0458 | 0.0463 | 0.0451 | 0.0472 | 0.0416 |
| TX | 0.3725 | 0.4389 | 0.4844 | 0.3932 | 0.4490 |

#### Centralized reference C_XGB (overall)

| Metric | Value |
|---|---:|
| AUPRC | 0.4921 |
| AUROC | 0.8310 |
| Brier | 0.01977 |
| Top-1% precision / recall / F1 | 0.985 / 0.304 / 0.464 |
| Top-5% precision / recall / F1 | 0.311 / 0.500 / 0.383 |
| Capture@1% | 0.351 |
| Capture@5% | 0.547 |
| Validation AUPRC (2023) | 0.4739 |

#### Centralized reference C_XGB (per state)

| State | AUPRC | AUROC | Brier | Capture@1% | Capture@5% |
|---|---:|---:|---:|---:|---:|
| CA | 0.4357 | 0.8225 | 0.02114 | 0.440 | 0.609 |
| FL | 0.5044 | 0.8320 | 0.02014 | 0.201 | 0.370 |
| IL | 0.5651 | 0.8486 | 0.01803 | 0.377 | 0.688 |
| NY | 0.4674 | 0.8223 | 0.02080 | 0.366 | 0.520 |
| TX | 0.5422 | 0.8398 | 0.01767 | 0.411 | 0.724 |
| **mean / worst / std / range (AUPRC)** | 0.5030 / 0.4357 / 0.0473 / 0.129 |  |  |  |  |
<!-- /AUTO:b3_results -->

#### Local vs federated, per state (AUPRC on the state's own test rows)
| State | Local (own state) | Direct | CF-FSD | C_XGB | Direct - Local [95% CI] | CF-FSD - Local [95% CI] | C_XGB - Direct [95% CI] | C_XGB - CF-FSD [95% CI] |
|---|---:|---:|---:|---:|---|---|---|---|
| CA | 0.3374 | 0.4436 | 0.4573 | 0.4357 | +0.106 [+0.087, +0.124] | +0.119 [+0.101, +0.136] | -0.008 [-0.014, -0.002] | -0.021 [-0.033, -0.011] |
| FL | 0.2171 | 0.4970 | 0.5054 | 0.5044 | +0.279 [+0.247, +0.311] | +0.287 [+0.255, +0.319] | +0.007 [-0.003, +0.019] | -0.001 [-0.014, +0.014] |
| IL | 0.3384 | 0.5518 | 0.5697 | 0.5651 | +0.211 [+0.170, +0.257] | +0.230 [+0.191, +0.270] | +0.014 [+0.004, +0.024] | -0.004 [-0.020, +0.011] |
| NY | 0.0472 | 0.4477 | 0.4557 | 0.4674 | +0.401 [+0.371, +0.433] | +0.410 [+0.379, +0.441] | +0.020 [+0.010, +0.030] | +0.012 [-0.002, +0.023] |
| TX | 0.4490 | 0.5385 | 0.5493 | 0.5422 | +0.089 [+0.068, +0.112] | +0.100 [+0.078, +0.121] | +0.004 [-0.003, +0.011] | -0.007 [-0.018, +0.004] |

Paired tax-unit-clustered bootstrap (300 replicates per state, seed 20260819, bootstrap means shown for the differences with percentile intervals). Pooled overall AUPRC differences (500 replicates): C_XGB - Direct +0.0047 [+0.0011, +0.0084]; C_XGB - CF-FSD -0.0062 [-0.0124, -0.0005]; CF-FSD - Direct +0.0109 [+0.0056, +0.0166].

#### Method summary (pooled test set; local rows are own-state, not pooled)
| Quantity | Local (5 own-state models) | G_XGB_DIRECT | G_XGB_CF_FSD | C_XGB |
|---|---:|---:|---:|---:|
| AUPRC (pooled) | not defined | 0.4875 | 0.4982 | 0.4921 |
| AUROC (pooled) | not defined | 0.8260 | 0.7931 | 0.8310 |
| Brier | not defined | 0.01922 | 0.01985 | 0.01977 |
| Top-1% precision / recall / F1 | per state | 0.994 / 0.311 / 0.473 | 1.000 / 0.303 / 0.465 | 0.985 / 0.304 / 0.464 |
| Top-5% precision / recall / F1 | per state | 0.298 / 0.490 / 0.371 | 0.328 / 0.501 / 0.397 | 0.311 / 0.500 / 0.383 |
| Capture@1% / @5% | per state | 0.364 / 0.596 | 0.369 / 0.604 | 0.351 / 0.547 |
| Mean state AUPRC | 0.2778 | 0.4957 | 0.5075 | 0.5030 |
| Worst-state AUPRC | 0.0472 (NY) | 0.4436 (CA) | 0.4557 (NY) | 0.4357 (CA) |
| State AUPRC std / range | 0.1367 / 0.402 | 0.0447 / 0.108 | 0.0465 / 0.114 | 0.0473 / 0.129 |
| Training / pipeline runtime | 1.4 s total | 35.0 s / 51.3 s | 244.2 s (teachers+student) / 261.7 s | 0.85 s / 21.8 s |
| Model size | 1.0 MB (5 models) | 0.42 MB | 1.20 MB | 0.42 MB |
| Training rows / federated jobs | 2,360 total / 0 | 2,360 / 1 | 400,000 / 6 | 2,360 / 0 |

#### Cross-state transfer (see the matrix above)
Models trained on one state are not systematically worse on other states: for example the CA model scores 0.392 on IL (own state 0.337) and the TX model 0.484 on IL (own 0.449). The NY model is near chance on every state (0.042-0.047), so its weakness is not a transfer problem. The matrix is descriptive; it does not replace the own-state baseline.

### Answers to the B3 questions
| # | Question | Evidence-based answer |
|---|---|---|
| 1 | Does federation beat isolated local learning? | Yes, for every state. Direct - Local AUPRC (point differences) +0.090 (TX) to +0.400 (NY); every paired 95% CI excludes zero. Mean own-state local AUPRC 0.278 vs 0.496 (Direct). |
| 2 | Which states benefit most? | NY (+0.400), FL (+0.280), IL (+0.213); least TX (+0.090) and CA (+0.106) (Direct - Local point differences). |
| 3 | Which states are reasonable locally? | TX (0.449, 83% of Direct; top-5% F1 0.423) and, more modestly, CA (0.337, 76% of Direct). FL (0.217) and especially NY (0.047, near the random level of about 0.033) are not. IL reaches 0.338 from only 2 positives, so positive count alone does not predict local quality. |
| 4 | Gap Direct vs C_XGB? | Small: AUPRC +0.0047 for C_XGB [+0.0011, +0.0084]; AUROC +0.0050; but C_XGB has lower capture@1% (0.351 vs 0.364) and capture@5% (0.547 vs 0.596), and higher top-5% precision (0.311 vs 0.298). Mean state AUPRC +0.0073. |
| 5 | Gap CF-FSD vs C_XGB? | CF-FSD is above C_XGB in AUPRC (+0.006; paired interval for C_XGB - CF-FSD [-0.0124, -0.0005]), capture@5% (+0.058), mean state (+0.0045) and worst state (+0.020); C_XGB is above in AUROC (+0.038). |
| 6 | Does CF-FSD close more of the centralized gap than Direct? | On AUPRC yes (it exceeds the reference; Direct closes 97% and CF-FSD 102% of the local-to-C_XGB gap in mean state AUPRC). The reference is not an upper bound for CF-FSD because CF-FSD also uses the 397,640 unaudited rows; on AUROC CF-FSD is further from C_XGB than Direct. |
| 7 | Strongest worst-state? | CF-FSD 0.4557 > Direct 0.4436 > C_XGB 0.4357 >> local 0.0472. |
| 8 | Smallest disparity? | Direct (std 0.0447, range 0.108), then CF-FSD (0.0465, 0.114), C_XGB (0.0473, 0.129); local models are far more dispersed (0.137, 0.402). |
| 9 | Best under limited audit budgets? | CF-FSD leads top-1% precision (1.000), capture@1% (0.369), top-5% F1 (0.397) and capture@5% (0.604), with small margins (0.006 to 0.013) over the next best; local models are well below. |
| 10 | Computational cost? | Local 1.4 s total; C_XGB 0.85 s train (21.8 s pipeline, mostly data preparation); Direct 35 s train (51 s pipeline, 1 federated job); CF-FSD 244 s train (262 s pipeline, 6 federated jobs). |

### Reproducibility
- 2 fresh Kaggle sessions (Run A, Run B): all six model files byte-identical, every score column differs by exactly 0.0, metrics identical, config/data contract/environment identical. Verdict **EXACT_MATCH** (only `training_summary.json` runtimes differed).

### Validation checks
- Independent validator, 12 checks, passed in both Kaggle runs including `independent_retrain` (all six models retrained independently from the raw tables; max prediction difference 0) and again locally on both runs (12/12, XGBoost 3.4.1 loading the Kaggle models). B3 tests: 37 passed locally. Preflight contract (rows, features, hashes, audits, states) PASS.
- Kaggle kernel version 1 (tests stage included: core, B2 and B3 suites) finished with status COMPLETE; its stage log could not be retrieved, so test-suite PASS on Kaggle for B3 is inferred from the completed status, not directly recorded.

### Interpretation
- Federation is essential here: every state is better with a federated model than alone, most strongly where local data are weakest, and the spread across states collapses (std 0.137 -> 0.045).
- The three pooled-label-regime models (Direct, C_XGB, and CF-FSD) lie within about 0.01 AUPRC of each other. Non-federated pooling of the same 2,360 audited rows (C_XGB) is statistically at most marginally better than federated Direct in AUPRC and worse in capture@5%, so the cost of federating the audited learning step is small in this setting.
- CF-FSD's advantage comes from using unaudited records, not from closing a federation gap.
- Does **not** show: that any ordering holds across training seeds, on real data, or with tuned hyper-parameters; that C_XGB is a performance ceiling.

### Limitations
- One seed per method (bootstrap measures test-sampling noise only); synthetic data; 47 audited positives, 2 in IL; local weights use own-state quantile (alternative using the pooled quantile not tested); per-state local metrics rely on small state test sets; C_XGB differs from federated Direct only through histogram construction, so differences of order 0.005 may reflect sketch effects.

### Next task (recorded, not started)
- Multi-seed replication of Direct, CF-FSD, Local and C_XGB (same regime) to separate method effects from training randomness; then decide whether to proceed to the FedProx-inspired, personalization or DNN tracks.

---

## Phase B3.5: Multi-Seed Training Robustness (COMPLETE)

### Experiment identity
- Phase B3.5; run date 2026-10-21; Kaggle kernel `aya320230201/multiseed-phase-b35-run` (version 1, tag `s5`); status **PASS** (5 of 5 seeds, 15 of 15 method runs validated).
- Purpose: test whether the B1-B3 conclusions are stable to training randomness or were an artifact of the single seed 20260819.

### Seed-sensitivity inspection (done before any multi-seed run)
- **Seed-controlled components.** All XGBoost models (Direct, 5 CF-FSD teachers, CF-FSD student, 5 locals, C_XGB) use `subsample=0.9` (row sampling per round) and `colsample_bytree=0.9` (column sampling per tree), both driven by the `seed` parameter; `sampling_method=uniform`, `colsample_bylevel=colsample_bynode=1`, `tree_method=hist`. CF-FSD has a **second** seeded component: audit-fold assignment (`taxsyn_fl.folds.balanced_audit_folds`, `numpy.random.default_rng(seed)`), coupled in B1 to the same `cfg.seed`.
- **Empirical probe** (`phase_b35_outputs/seed_sensitivity_report.json`; B3 Local/Centralized training with seeds 20260819 vs 20260820, XGBoost 3.4.1 locally): with the real configuration every model's hash differs, all 160 trees differ, and individual test scores differ by up to 0.51-0.91 (CA 0.751, FL 0.510, IL 0.781, NY 0.789, TX 0.648, C_XGB 0.913). **Control** (`subsample=1`, `colsample_bytree=1`): all six models are byte-identical and prediction differences are 0.0. So seeds matter only through the two sampling mechanisms, and they matter. Fold assignment also depends on the seed: 80.7% of the 2,360 audited rows change fold between those two seeds (positives remain evenly spread in both).
- Answers: (1) yes, the seed materially changes training; (2) yes, CF-FSD has fold assignment as an additional seeded component; (3) see the component table in `DESIGN_DECISIONS.md`.

### Design decisions (declared before running; `fl/phase_b35_multiseed_xgb/DESIGN_DECISIONS.md`)
- **Seeds (pre-declared, all reported, none discarded or tuned):** 20260819 (original), 20260820, 20260821, 20260822, 20260823.
- **Training randomness isolated:** the experiment seed controls the XGBoost seed only. CF-FSD fold assignment stays fixed at `fold_seed = 20260819` for every seed (implemented additively by wrapping `balanced_audit_folds` inside the B3.5 runner; frozen B1 code untouched). Fold-assignment sensitivity is a separate ablation, not performed here.
- Everything else identical to B1-B3 (release, split, 141 features, 2,360 audits, 160 rounds, hyper-parameters, weights, federated runtime, metrics). Pooled evaluation and own-state local evaluation are kept separate as in B3.

### Setup / runtime / environment
- Kaggle environment as in Shared definitions (identical to B1-B3 software stack). Per seed: Direct (1 federated job), CF-FSD (6 federated jobs), five Local models and C_XGB (plain XGBoost). Seed loop 2,001 s for five seeds (about 400 s per seed). Code dataset `aya320230201/tax-fraud-multiseed-phase-b35-code` (115 files).
- Each method run was validated by its independent validator on Kaggle (Direct 12 checks, CF-FSD 13, B3 12): 15 of 15 passed; seed 20260821 was re-validated locally on all three (12/12, 12/12, 13/13).

### Independent audit of the experimental control (post-run)
- `fl/phase_b35_multiseed_xgb/audit_b35.py` (written independently of the runner and aggregator; 10 checks, all PASS; result `phase_b35_outputs/comparison/audit_b35.json`): declared seed list equals the seeds found and each seed is recorded in `run_config.json`, run manifests and 120 model-level seed fields; **CF-FSD audit folds are identical across all five seeds and identical to the frozen B1 folds (key order and values)**; the folds are exactly those regenerated from `fold_seed` 20260819 (a different fold seed changes 1,904 of 2,360 audited rows, so the audit can tell them apart); only the seed differs between seeds (21 config/contract/parameter groups constant); software environment constant (XGBoost 3.1.2, `USE_FEDERATED=True`); every model has 5 distinct hashes over 5 seeds; all runs completed and validated (Direct 1 federated job, CF-FSD 6 per seed); the frozen B1/B2/B3 manifests' 33 artifact hashes still match.
- The audit first failed one check because the auditor compared the seed-level `environment.json` against the manifest schema; that was an auditor defect (fixed, tested), not a data problem.
- Manually repeated fold check (pandas): all five seeds' `audit_fold` equals the frozen B1 `audit_fold`.

### Codex tasks used in B3.5
| Task | Produced |
|---|---|
| I1 | per-seed runner `run_seed.py`, fold-seed decoupling `fixed_folds.py`, seed-sensitivity inspection and probe `seed_sensitivity.py`, config loader, tests |
| I1b | corrected the synthetic test fixture (consistent contracts and process records) so the end-to-end runner test validates |
| I2 | Kaggle runner, kernel and code-package builders for the multi-seed kernel, tests |
| I3 | aggregation and comparison tool `aggregate_b35.py` (per-seed table, mean/std/min/max, paired differences, local-vs-federated stability, rank and noise analyses, frozen-run equivalence), tests; one denominator fix made by me (win counts use seeds with data) |
| E, E2 | independent audit `audit_b35.py` (fixed folds, seed identity, environment, completion), then a fix to its environment schema |
| D, D2 | `research/analysis/check_tracker_integrity.py` (tracker never loses or overwrites historical text; refresh touches only AUTO blocks), then an approved-edits mechanism for three logged corrections |
Every Codex diff was reviewed; tests were run by me (B3.5: 37 passed; tracker checks: 11 passed). Review findings that changed my results: one auditor defect (E2) and the integrity checker exposing three tracker edits whose corrections were not yet logged (now logged).

### Known weaknesses of the tracker tool (from the D review, not fixed)
- `tracker_tool.py refresh` silently skips a recognised block whose markers are missing, and replaces blocks with independent non-greedy regexes, so a malformed marker structure would not be rejected before writing. Run `check_tracker_integrity.py` after every refresh or hand edit.

### Outputs
- `phase_b35_outputs/seed_<S>/{direct,cf_fsd,b3}/` (each with `models/`, predictions parquet, `metrics.json`, `run_manifest.json`, `validation_report.json`) and `seed_record.json` per seed; summaries in `phase_b35_outputs/`: `seed_sensitivity_report.json`, `seed_results.{csv,json}`, `summary_statistics.csv`, `paired_seed_differences.csv`, `local_federated_seed_stability.csv`, `comparison/` (also `audit_b35.json`, `paired_vs_centralized.csv`, `rank_stability.csv`, `variability_vs_effect.csv`, `frozen_equivalence.json`, `seed_status.json`, `b35_tables.md`), report `phase_b35_outputs/B35_REPORT.md`. Code `fl/phase_b35_multiseed_xgb/`.

### Results across seeds (sample standard deviation, n = 5)
<!-- AUTO:b35_multiseed -->
| Model (5 seeds, mean +/- sample std) | AUPRC | AUROC | Brier | Cap@1 | Cap@5 | Worst-state AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| G_XGB_DIRECT | 0.4800 +/- 0.0060 | 0.8272 +/- 0.0019 | 0.01950 +/- 0.00034 | 0.356 +/- 0.007 | 0.588 +/- 0.040 | 0.4332 +/- 0.0076 |
| G_XGB_CF_FSD | 0.5036 +/- 0.0157 | 0.8051 +/- 0.0082 | 0.01990 +/- 0.00032 | 0.364 +/- 0.007 | 0.624 +/- 0.020 | 0.4616 +/- 0.0166 |
| C_XGB | 0.4787 +/- 0.0091 | 0.8285 +/- 0.0026 | 0.01986 +/- 0.00037 | 0.360 +/- 0.009 | 0.564 +/- 0.028 | 0.4285 +/- 0.0060 |
<!-- /AUTO:b35_multiseed -->

Seed-by-seed pooled test results:

| Seed | Direct AUPRC | CF-FSD AUPRC | C_XGB AUPRC | CF-FSD - Direct | Direct AUROC | CF-FSD AUROC | Direct worst-state | CF-FSD worst-state |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20260819 | 0.4875 | 0.4982 | 0.4921 | +0.0107 | 0.8260 | 0.7931 | 0.4436 | 0.4557 |
| 20260820 | 0.4728 | 0.5069 | 0.4725 | +0.0342 | 0.8267 | 0.8049 | 0.4231 | 0.4633 |
| 20260821 | 0.4779 | 0.4798 | 0.4688 | +0.0019 | 0.8252 | 0.8054 | 0.4315 | 0.4373 |
| 20260822 | 0.4769 | 0.5119 | 0.4823 | +0.0350 | 0.8298 | 0.8163 | 0.4312 | 0.4698 |
| 20260823 | 0.4849 | 0.5213 | 0.4778 | +0.0364 | 0.8284 | 0.8058 | 0.4367 | 0.4817 |

Other pooled summaries (mean +/- std, min to max): Direct AUPRC 0.4800 +/- 0.0060 (0.4728-0.4875), AUROC 0.8272 +/- 0.0019, Brier 0.01950 +/- 0.00034, top-5% F1 0.372 +/- 0.005, capture@1% 0.356 +/- 0.007, capture@5% 0.588 +/- 0.040 (0.528-0.630), mean-state AUPRC 0.4889, state AUPRC std 0.0464, range 0.1158. CF-FSD AUPRC 0.5036 +/- 0.0157 (0.4798-0.5213), AUROC 0.8051 +/- 0.0082, Brier 0.01990 +/- 0.00032, top-1% precision 0.9996 +/- 0.0005, top-5% F1 0.407 +/- 0.015, capture@1% 0.364 +/- 0.007, capture@5% 0.624 +/- 0.020, mean-state AUPRC 0.5126, state std 0.0447, range 0.1098. C_XGB AUPRC 0.4787 +/- 0.0091 (0.4688-0.4921), AUROC 0.8285 +/- 0.0026, Brier 0.01986 +/- 0.00037, mean-state 0.4880, worst-state 0.4285, state std 0.0473, range 0.1186. Cost across seeds: Direct 50.9 +/- 0.9 s (1 federated job), CF-FSD 259.3 +/- 0.9 s (6 jobs), C_XGB 0.83 s training; model sizes 0.42 / 1.19 / 0.41 MB.

#### Paired CF-FSD minus Direct, per seed (n = 5; not a significance test)
| Metric | Mean | Std | Min | Max | CF-FSD better / Direct better |
|---|---:|---:|---:|---:|---:|
| AUPRC | +0.0236 | 0.0161 | +0.0019 | +0.0364 | 5 / 0 |
| AUROC | -0.0221 | 0.0070 | -0.0329 | -0.0136 | 0 / 5 |
| Brier (lower better) | +0.00040 | 0.00036 | -0.00001 | +0.00089 | 1 / 4 |
| Top-1% precision | +0.0163 | 0.0117 | +0.0056 | +0.0345 | 5 / 0 |
| Top-5% precision | +0.0387 | 0.0173 | +0.0122 | +0.0523 | 5 / 0 |
| Top-5% F1 | +0.0350 | 0.0186 | +0.0064 | +0.0489 | 5 / 0 |
| Capture@1% | +0.0087 | 0.0041 | +0.0048 | +0.0136 | 5 / 0 |
| Capture@5% | +0.0362 | 0.0388 | +0.0080 | +0.1038 | 5 / 0 |
| Mean-state AUPRC | +0.0237 | 0.0161 | +0.0015 | +0.0361 | 5 / 0 |
| Worst-state AUPRC | +0.0283 | 0.0180 | +0.0058 | +0.0450 | 5 / 0 |
| State AUPRC std (lower better) | -0.0017 | 0.0021 | -0.0033 | +0.0018 | 4 / 1 |
| State AUPRC range (lower better) | -0.0060 | 0.0071 | -0.0117 | +0.0058 | 4 / 1 |

Per-state CF-FSD minus Direct AUPRC is positive in 5/5 seeds for CA, FL, NY and TX and 4/5 for IL (-0.0059 in one seed).

#### Local vs federated stability (own-state AUPRC across seeds)
| State | Local mean +/- std | Direct mean +/- std | CF-FSD mean +/- std | Mean gain Direct-Local (min over seeds) | Direct wins | CF-FSD wins |
|---|---:|---:|---:|---:|---:|---:|
| CA | 0.301 +/- 0.042 | 0.433 +/- 0.008 | 0.462 +/- 0.016 | +0.133 (+0.098) | 5/5 | 5/5 |
| FL | 0.213 +/- 0.011 | 0.492 +/- 0.004 | 0.511 +/- 0.014 | +0.278 (+0.262) | 5/5 | 5/5 |
| IL | 0.339 +/- 0.006 | 0.549 +/- 0.004 | 0.571 +/- 0.015 | +0.210 (+0.200) | 5/5 | 5/5 |
| NY | 0.045 +/- 0.002 | 0.441 +/- 0.008 | 0.465 +/- 0.014 | +0.396 (+0.386) | 5/5 | 5/5 |
| TX | 0.453 +/- 0.020 | 0.530 +/- 0.008 | 0.554 +/- 0.018 | +0.077 (+0.059) | 5/5 | 5/5 |

No state flips in any seed. Local variability differs by state (CA std 0.042 with a low of 0.229 in seed 20260823; NY essentially constant near chance).

#### Centralized reference stability (paired across seeds)
- Direct minus C_XGB: AUPRC +0.0013 +/- 0.0066 (Direct higher in 3/5, C_XGB in 2/5); AUROC -0.0013 (C_XGB higher in 4/5); Brier -0.0004 (Direct lower in 4/5); worst-state AUPRC +0.0048 (Direct higher in 4/5); capture@5% +0.0235 +/- 0.0555 (3/5). Direct and C_XGB are statistically indistinguishable on AUPRC across seeds.
- CF-FSD minus C_XGB: AUPRC +0.0249 +/- 0.0159 (5/5 higher), top-5% F1 +0.033 (5/5), capture@5% +0.060 (5/5), worst-state AUPRC +0.0331 (5/5); AUROC -0.0234 (C_XGB higher in 5/5); capture@1% +0.0043 (3/5, mixed); Brier mixed (CF-FSD lower in 2/5).
- C_XGB is a label-regime-matched pooled reference, not an upper bound.

#### Rank stability and training noise vs method effect
- Model ordering is stable for CF-FSD vs Direct on AUPRC (5/5), AUROC (Direct higher 5/5), top-1% precision, top-5% F1, capture@1%, capture@5% and worst-state AUPRC (CF-FSD higher 5/5 each). Orderings involving C_XGB flip between seeds on AUPRC (Direct vs C_XGB 3/2), capture@1% (CF-FSD is best in 3 seeds and C_XGB in 2) and Brier (CF-FSD vs C_XGB 2/3). State-dispersion orderings are unstable (four distinct orderings across seeds).
- Training noise (std across seeds): AUPRC Direct 0.0060, CF-FSD 0.0157, C_XGB 0.0091, versus a mean paired CF-FSD - Direct gap of 0.0236 (effect-to-noise about 1.5 using the std of the paired difference); capture@5% noise (Direct 0.040) is as large as the gap (0.036). Seed-to-seed variation in CF-FSD AUPRC (range 0.041) is larger than the single-seed B2 gap (0.011).

### Equivalence of seed 20260819 to the frozen runs
- Plain XGBoost models (5 locals, C_XGB) are **byte-identical** to B3. Federated models are **numerically equivalent but not bitwise identical**: Direct differs from B2 in float-level leaf values (max score difference 3.6e-07; AUPRC 0.4874697 vs 0.4874697 at 1e-8 and equal to the historical 2026-08-23 value), CF-FSD teachers 0, 2 and 4 are byte-identical while teachers 1 and 3 and the student differ slightly (max student score difference 4.0e-04; AUPRC 0.498205 vs frozen 0.498207). The fold seed decoupling therefore reproduces the original configuration, and the residual differences come from the federated runtime (float summation order across workers), not from the seed change.

### Answers to the B3.5 questions
| # | Question | Answer (n = 5 seeds) |
|---|---|---|
| 1 | Does the seed materially change XGBoost results? | Yes. Models and trees differ for every seed; AUPRC std 0.006 (Direct), 0.016 (CF-FSD), 0.009 (C_XGB); the control without subsampling shows no seed effect. |
| 2 | Is CF-FSD's AUPRC advantage over Direct stable? | Yes in sign (5/5 seeds), not in size (+0.002 to +0.036, mean +0.024). The single-seed B2 gap (+0.011) was among the smaller ones. |
| 3 | Is Direct's AUROC / Brier advantage stable? | AUROC yes (Direct higher 5/5, mean -0.022 for CF-FSD). Brier mostly (Direct lower in 4/5; one seed marginally reversed by 1e-5; differences small). |
| 4 | Is CF-FSD's audit-budget advantage stable? | Yes in sign for top-1% precision, top-5% precision/F1, capture@1% and capture@5% (5/5 each), but with large spread for capture@5% (Direct 0.528-0.630). |
| 5 | Does federation beat Local in all states? | Yes, 5/5 seeds in every state, for both Direct and CF-FSD; smallest observed gain +0.059 (TX). |
| 6 | Is the state-disparity conclusion stable? | Local vs federated: yes (std 0.14 -> 0.04-0.05 in every seed). CF-FSD vs Direct disparity: **not** stable. B2's "CF-FSD widens dispersion" was the seed-20260819 outcome; in 4/5 seeds CF-FSD has smaller std and range. |
| 7 | Does any model ranking reverse? | Direct vs C_XGB is mixed on AUPRC (3/2) and capture@1% (2/3) and C_XGB is higher on AUROC in 4/5 seeds; CF-FSD vs Direct does not reverse on the main ranking metrics (AUPRC, top-of-list, worst-state: CF-FSD 5/5; AUROC: Direct 5/5); state-dispersion rankings reverse. |
| 8 | How large is training randomness vs method differences? | Larger than the Direct-vs-C_XGB gap (std 0.006-0.009 vs mean +0.001); the CF-FSD - Direct AUPRC gap (mean +0.024) is about 1.5 standard deviations of the paired seed-to-seed difference (0.016); much smaller than the local-vs-federated gaps (+0.06 to +0.40). |
| 9 | Robust enough for the paper? | Local < federated and CF-FSD > Direct on AUPRC / top-of-list metrics / worst-state, Direct >= CF-FSD on AUROC: robust in sign. Magnitudes, Direct vs C_XGB, C_XGB being slightly above Direct, and the dispersion claim: not robust and must be stated as seed-averaged ranges. |

### Interpretation
- **PARTIALLY ROBUST.** Directional conclusions from B1-B3 hold across five seeds; three single-seed statements do not: (a) the CF-FSD advantage is about twice as large on average as the seed-20260819 value, (b) C_XGB is not systematically above Direct (seed 20260819 was the highest-scoring seed for both Direct and C_XGB), (c) CF-FSD does not consistently widen state disparity.
- Does **not** show: significance (n = 5, sample std; the earlier paired bootstrap measures test-sample uncertainty and this experiment measures training randomness; they are different and neither substitutes for the other); sensitivity to fold assignment; behaviour on real data or after tuning.

### Limitations
- Five seeds; seed set pre-declared but small; only the XGBoost seed varies (fold assignment fixed); federated runs contain small non-seed numerical nondeterminism (see equivalence section); synthetic data; 47 audited positives; no hyper-parameter tuning.

### Next task (recorded, not started)
- Optional ablation of CF-FSD fold assignment (vary `fold_seed` only) and, if the paper needs tighter intervals, more seeds; then decide on the FedProx-inspired, personalization or DNN tracks.

---

## Phase B3.6: CF-FSD Fold-Assignment Sensitivity (COMPLETE)

### Experiment identity
- Phase B3.6; run date 2026-10-24; Kaggle kernel `aya320230201/foldseed-phase-b36-run` (version 1, tag `run1`); status **PASS** (5 of 5 fold-seed runs completed, validated and audited).
- Purpose: test whether the CF-FSD results depend on the particular audit-fold assignment (the B1 fold seed 20260819), with the XGBoost training seed fixed. Reverse of B3.5, which varied the training seed with folds fixed.

### Design decisions (declared before running; `fl/phase_b36_fold_sensitivity/DESIGN_DECISIONS.md`, `configs/b36_fold_seeds.yaml`)
- **Fold seeds (pre-declared, all reported, none discarded):** 20260819, 20260820, 20260821, 20260822, 20260823. Chosen as the original seed and its four consecutive successors before any B3.6 result existed.
- **Training seed fixed:** 20260819 for all five teachers and the student in every run. Only the seed given to `balanced_audit_folds` (K = 5, unchanged algorithm) varies; everything else is identical to B1 (release, split, 141 features, 2,360 audits, IPW, hyper-parameters, 160 rounds, pseudo-target, federated runtime, evaluation).
- Not rerun: Direct, Local, Centralized. Direct reference = B3.5 `seed_20260819/direct` (training seed 20260819; AUPRC 0.4875, the highest of the five B3.5 Direct seeds, so AUPRC gaps against it are conservative). No other pairing is made.

### Setup / runtime / environment
- Same Kaggle environment as B1-B3.5 (XGBoost 3.1.2, `USE_FEDERATED=True`); per fold seed 6 federated jobs; pipeline time 188.7 +/- 1.2 s (fold loop about 211 s per seed including validation). Code dataset `aya320230201/tax-fraud-foldseed-phase-b36-code` (133 files). Kaggle stages env, tests (55 passed), data, contract, smoke and folds all PASS.

### Fold audit
- B1 validator (13 checks, on Kaggle) passed for 5 of 5 runs. Fold validator `fold_validator.py` (10 checks, run locally on every run): all 2,360 operational audited rows held out exactly once; none in two folds or missing; unaudited rows carry sentinel -1; research/random channel absent (audited rows equal `operational_audits_train` in the contract); stored folds equal a fresh `balanced_audit_folds` recomputation; teacher k never trains on fold k; audited base score equals the excluding teacher's score; pseudo-target formula reproduced; training seed 20260819 recorded.
- Independent audit `audit_b36.py` (13 of 13 checks PASS; `phase_b36_outputs/comparison/audit_b36.json`): fold seed 20260819 equals the frozen B1 folds exactly; every fold seed's folds equal their recomputation; any two fold seeds differ on 77.7%-81.9% of audited rows; teacher/student hashes differ across fold seeds; only the fold assignment differs between runs; environment constant; frozen B1/B2 hashes intact; the original-seed run reproduces B3.5 seed 20260819 (AUPRC difference 5.4e-10). The first real-data audit run failed one check because the auditor expected feature names that the artifacts do not store (they record the count 141 and every model's `num_feature`); that was an auditor defect, fixed, not a data problem.

Fold composition (identical for all five fold seeds; only membership changes):

| Fold | Audited rows | Positives | CA / FL / IL / NY / TX rows | CA / FL / IL / NY / TX positives |
|---:|---:|---:|---|---|
| 0 | 474 | 13 | 149 / 87 / 50 / 79 / 109 | 4 / 2 / 1 / 3 / 3 |
| 1 | 473 | 10 | 149 / 87 / 50 / 79 / 108 | 3 / 1 / 1 / 2 / 3 |
| 2 | 472 | 8 | 149 / 86 / 50 / 79 / 108 | 3 / 1 / 0 / 2 / 2 |
| 3 | 471 | 8 | 149 / 86 / 49 / 79 / 108 | 3 / 1 / 0 / 2 / 2 |
| 4 | 470 | 8 | 148 / 86 / 49 / 79 / 108 | 3 / 1 / 0 / 2 / 2 |

Positives per fold: min 8, max 13 for every fold seed (47 total).

### Results by fold seed (CF-FSD, training seed 20260819)

| Fold seed | AUPRC | AUROC | Brier | Cap@1 | Cap@5 | Worst-state AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| 20260819 (original) | 0.4982 | 0.7931 | 0.01985 | 0.369 | 0.604 | 0.4557 |
| 20260820 | 0.4932 | 0.8035 | 0.02022 | 0.373 | 0.607 | 0.4523 |
| 20260821 | 0.5108 | 0.8171 | 0.02044 | 0.366 | 0.539 | 0.4689 |
| 20260822 | 0.5129 | 0.8138 | 0.01989 | 0.371 | 0.649 | 0.4723 |
| 20260823 | 0.5156 | 0.8103 | 0.01925 | 0.352 | 0.633 | 0.4750 |
| **mean +/- sample std** | 0.5061 +/- 0.0099 | 0.8076 +/- 0.0095 | 0.01993 +/- 0.00045 | 0.366 +/- 0.008 | 0.606 +/- 0.042 | 0.4648 +/- 0.0102 |
| min - max | 0.4932 - 0.5156 | 0.7931 - 0.8171 | 0.01925 - 0.02044 | 0.352 - 0.373 | 0.539 - 0.649 | 0.4523 - 0.4750 |

### Fold-seed versus training-seed variability (CF-FSD, sample std, n = 5 each)

| Metric | Training-seed std (B3.5) | Fold-seed std (B3.6) | Fold / training | Larger source |
|---|---:|---:|---:|---|
| auprc | 0.0157 | 0.0099 | 0.63 | training |
| auroc | 0.0082 | 0.0095 | 1.16 | fold |
| brier | 0.00032 | 0.00045 | 1.43 | fold |
| capture_1pct | 0.0065 | 0.0085 | 1.30 | fold |
| capture_5pct | 0.0200 | 0.0423 | 2.11 | fold |
| worst_state_auprc | 0.0166 | 0.0102 | 0.61 | training |

### CF-FSD minus Direct (same training seed 20260819)

| Fold seed | AUPRC | Cap@1 | Cap@5 | Worst-state AUPRC | AUROC | Brier (positive = CF-FSD worse) |
|---|---:|---:|---:|---:|---:|---:|
| 20260819 | +0.0107 | +0.0055 | +0.0080 | +0.0121 | -0.0329 | +0.00063 |
| 20260820 | +0.0057 | +0.0094 | +0.0107 | +0.0087 | -0.0225 | +0.00100 |
| 20260821 | +0.0234 | +0.0022 | -0.0578 | +0.0252 | -0.0089 | +0.00122 |
| 20260822 | +0.0254 | +0.0074 | +0.0529 | +0.0286 | -0.0122 | +0.00067 |
| 20260823 | +0.0281 | -0.0119 | +0.0365 | +0.0314 | -0.0156 | +0.00003 |
| CF-FSD better in | 5/5 | 4/5 | 4/5 | 5/5 | 0/5 | 0/5 |

### Interpretation
- **PARTIALLY ROBUST.** The CF-FSD AUPRC advantage over Direct holds in 5 of 5 fold assignments (mean +0.0187, smallest +0.0057) and worst-state AUPRC in 5 of 5; every fold-seed AUPRC (0.4932 minimum) and worst-state AUPRC (0.4523 minimum) exceeds the best B3.5 Direct seed (0.4875; 0.4436). The AUROC and Brier disadvantages also persist (0/5 and 0/5 better). Top-5% capture is not stable: range 0.539 - 0.649, and at fold seed 20260821 CF-FSD is 0.058 below Direct.
- **Fold versus training randomness:** AUPRC and worst-state AUPRC vary more with the training seed (fold/training about 0.6); AUROC, Brier and Cap@1 vary modestly more with the fold assignment (1.2-1.4x); Cap@5 varies about twice as much with the fold assignment (2.1x). Neither source dominates.
- **Original B1 fold: UNFAVORABLE (mildly).** It ranks 4/5 on AUPRC (0.4982 vs mean 0.5061; 0.8 std below), 5/5 on AUROC (1.5 std below), 4/5 on worst-state AUPRC, and is typical on Cap@1 and Cap@5. The headline B1 AUPRC was not inflated by the fold choice (the other four fold seeds average 0.5081). A rank of 4 of 5 is weak evidence.
- **Uneven positives:** the number of held-out positives per fold (13/10/8/8/8) is identical for every fold seed, so the counts were not varied; the fold seed only changes which rows fill each fold (consistent with the round-robin placement inside `balanced_audit_folds`). This is a limitation: teacher 0 always holds out 13 positives.
- Does **not** show: statistical significance (n = 5); a joint fold x training grid (the two sources were varied one at a time); other K, other audit budgets, real data, or tuned models; Direct was not rerun with alternative randomness.

### Codex tasks used in B3.6
| Task | Produced | Review outcome |
|---|---|---|
| A | fold-seed runner `run_fold_seed.py`, `b36_config.py`, tests | accepted; test import path fixed by me |
| B | fold validator `fold_validator.py`, tests | one defect found by me (swapped axes in the OOF teacher lookup), fixed; validator passes on frozen B1 and all five runs |
| K | Kaggle runner, kernel and package builders, tests | accepted after diffing against B3.5 |
| D | `aggregate_b36.py`, tests | accepted; Codex created unremovable uv cache directories `.tmp-b36-cache`, `.tmp-b36-venv` in the repository root (untracked, outside `fl/`) |
| C | independent audit `audit_b36.py`, tests | fixture bug and a wrong spec assumption (feature names) fixed by me |
| E | tracker tooling: B3.6 overview row, integrity checks for this section | reviewed; one test defect found by me (clean mini-tracker test picked up the real `b36_section.md`), fixed; tracker tests 19 passed; integrity checker 6/6 PASS after the update |

### Outputs
- `phase_b36_outputs/fold_seed_<S>/` (B1-format run directories plus `fold_record.json`, `fold_assignment.json`, `fold_validation.json`), `fold_seed_results.{csv,json}`, `fold_composition.csv`, `fold_variability_summary.csv`, `training_vs_fold_variability.csv`, `audit_b36.json`, `comparison/` (also `cf_vs_direct_by_fold.csv`, `original_fold_position.csv`, `b36_summary.json`, `b36_tables.md`, `supplementary_b36.json`), `B36_REPORT.md`, `provenance/`. Code `fl/phase_b36_fold_sensitivity/`.

### Next task (recorded, not started)
- Optional: a joint fold x training-seed grid or a varied-composition fold strategy if the paper needs it; otherwise decide on the FedProx-inspired, personalization or DNN tracks.

---

## Corrections log
| Date | Previous statement | New evidence | Corrected conclusion |
|---|---|---|---|
| 2026-10-20 | The historical CF-FSD hang (second sequential federated job) was attributed to `fork()` after the parent process had initialised OpenMP via `Booster.predict` between jobs. | Kaggle hang experiment (Python 3.13, `fork` default, XGBoost 3.1.2): the legacy runtime hung on its second job in 6 of 6 trials, **including 3 trials with no parent-side prediction**; the repaired fresh-process runtime had 0 hangs in 3 trials and in the 6-job stress test. | The OpenMP-in-parent explanation is **not supported**. What is established: the legacy fork-based runtime reproducibly hangs on the second job on Kaggle Linux and the repaired fresh-process runtime does not. The precise trigger (for example state left by loading a booster, or gRPC state across `fork`) is not isolated. |
| 2026-10-20 | The earlier smoke check required every process, including the tracker, to exit 0. | The XGBoost 3.1.2 tracker never exits on its own; it is terminated by the runtime after all workers exit 0. | Accept tracker exit 0 or runtime-terminated (SIGTERM) only when all workers exited 0 (and no orphans). |
| 2026-10-20 | The historical runs were presumed WSL2. | Repository evidence: `/mnt/e/...` traceback paths and README commands; XGBoost 3.1.2 Linux library contains the federated server string, the Windows library does not. | Linux userland on a Windows host (WSL) is strongly inferred; WSL1/WSL2 version and `build_info` were never recorded. Phase B1-B3 do not depend on it (Kaggle Linux used). |
| 2026-10-21 | Float64 recomputation of Brier was treated as bit-comparable to the runner's value. | Runners score float32 predictions against int8 labels; float64 arithmetic differs by about 1e-9. | Validators and comparison tools recompute with the stored dtypes. |

| 2026-10-21 | C_XGB (pooled audited rows) was described as an upper/reference model for the federated methods. | B3 results: CF-FSD exceeds C_XGB in AUPRC (+0.006), capture@5% (+0.058) and worst-state AUPRC (+0.020); Direct exceeds C_XGB in capture@1% and @5%. | C_XGB is a label-regime-matched pooled reference, not an upper bound: CF-FSD also uses the 397,640 unaudited rows, and differences of order 0.005 between C_XGB and federated Direct may reflect histogram-construction effects. |
| 2026-10-21 | (Process) Kaggle kernel version 2 of the B3 kernel was pushed before downloading version 1's output. | The CLI could only retrieve the latest version's output; version 1's stage log was lost. | B3 results come from versions 2 and 3 (two fresh sessions). Lesson: download each run's output before pushing the next version. |
| 2026-10-21 | B2 conclusion from the single seed 20260819: CF-FSD gives a small AUPRC gain (+0.011) and widens state dispersion. | B3.5 (5 seeds): CF-FSD - Direct AUPRC +0.024 on average (+0.002 to +0.036, positive 5/5); state AUPRC std/range smaller for CF-FSD in 4/5 seeds (mean -0.0017 / -0.006). Seed 20260819 was the only seed with wider CF-FSD dispersion. | The CF-FSD advantage is consistent in sign and about twice as large on average as the B2 single-seed value; the "wider dispersion" statement is not robust and should not be carried forward. |
| 2026-10-21 | B3: C_XGB is slightly above federated Direct on AUPRC (+0.0047). | B3.5: Direct - C_XGB AUPRC +0.0013 +/- 0.0066 (Direct higher in 3/5 seeds); seed 20260819 was the highest seed for both Direct (0.4875) and C_XGB (0.4921). | Direct and the centralized reference are indistinguishable on AUPRC across seeds; C_XGB is higher on AUROC in 4/5 seeds. |
| 2026-10-21 | B1/B2 reproducibility "EXACT_MATCH" was read as federated training being bitwise reproducible. | B3.5 seed 20260819 (a third session, same code, same seed): plain XGBoost models byte-identical to B3, but federated Direct, CF-FSD teachers 1 and 3 and the student differ at float level (max score difference 3.6e-07 Direct, 4.0e-04 student; AUPRC changes of 1e-8 and 2e-6). | Federated XGBoost runs are numerically equivalent but not guaranteed bitwise identical across sessions (cause: float summation order across workers, not the seed); the earlier two-run exact matches were true for those pairs only. Plain (non-federated) XGBoost is bitwise reproducible. |
| 2026-10-21 | B2 section stated run 2 pipeline time 55.5 s (typed from memory when the tracker was created). | `run_manifest.json` of B2 run 2: `timings_seconds` total_s 56.04, train_s 39.16. | Corrected to 56.0 s (training 39.2 s). The original wording is preserved in `tracker_template.md`. |
| 2026-10-21 | B2 section listed per-state CF-FSD minus Direct AUPRC gains (CA +0.0134, FL +0.0078, IL +0.0181, NY +0.0083, TX +0.0111) that were bootstrap means. | Point differences from the comparison table: CA +0.0136, FL +0.0084, IL +0.0179, NY +0.0080, TX +0.0108. | Corrected to point differences; the interval statement (excluding zero for CA, IL, TX only) is unchanged. |
| 2026-10-24 | B3.5 "Open items" and "Next task" listed CF-FSD fold-assignment sensitivity as untested. | B3.6 (5 fold seeds, training seed fixed): CF-FSD AUPRC 0.5061 +/- 0.0099 (0.4932-0.5156); advantage over Direct in 5/5 fold assignments; the original B1 fold ranks 4/5 on AUPRC (mildly unfavorable, not favorable). | Fold sensitivity is now tested; the B1 headline AUPRC was not inflated by the fold choice; capture@5% is the metric most affected by fold assignment (std 2.1x the training-seed std). |

## Open items and global limitations
- Five training seeds (B3.5, fold assignment fixed) and five fold seeds (B3.6, training seed fixed) were varied separately, not jointly; held-out positive counts per fold (13/10/8/8/8) do not vary with the fold seed; n = 5 in each study limits significance statements.
- Synthetic data only; no real-data evidence.
- Federation simulated on one machine over unencrypted local gRPC; no secure aggregation, TLS verification or governance workflow tested.
- Code was uncommitted on branch `phase-b1-cf-fsd` during B1-B3; Kaggle runs record code identity through code-dataset hashes (`code_identity.json`, B2 onward).
- No threshold-based overall precision/recall/F1 for any method.

## Change log
| Date | Change |
|---|---|
| 2026-10-21 | Tracker created with B1 and B2 backfilled from frozen artifacts; B3 section opened. |
| 2026-10-21 | B3 completed (Local x5, C_XGB; two fresh Kaggle runs EXACT_MATCH); B3 section, cross-phase table and two corrections added. |
| 2026-10-21 | B3.5 completed (5 pre-declared XGBoost seeds; 15/15 method runs validated); B3.5 section, multi-seed tables, overview row and three corrections added. |
| 2026-10-21 | Maintenance rule in the header updated: frozen phases extended from B1/B2 to B1, B2, B3 and B3.5 outputs (maintenance rule edit; original wording in `tracker_template.md`). |
| 2026-10-23 | B3.5 post-run review: independent fixed-fold/seed audit (10/10 PASS), tracker integrity checker (all PASS), Codex task list and tracker-tool weaknesses recorded; no results changed. |
| 2026-10-24 | B3.6 completed (5 pre-declared fold seeds, training seed fixed; 5/5 runs validated; independent audit 13/13 PASS); B3.6 section, overview row and one correction added; frozen-phase rule extended to B3.6 (maintenance rule edit; original wording in `tracker_template.md`); open-items line updated. |
