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
- Phases B1 and B2 are frozen (hash manifests in `tax-fraud-fl-security-framework/fl/phase_b2_direct_fedxgb/provenance/`). B3 outputs live in separate folders.

## Overview
<!-- AUTO:overview -->
<!-- /AUTO:overview -->

## Cross-phase summary (test years 2024-2025, 200,000 records)
<!-- AUTO:crossphase -->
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
<!-- /AUTO:b1_overall -->

### State-level results
<!-- AUTO:b1_states -->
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
- Kaggle environment as in Shared definitions; 1 federated job (5 workers + tracker, fresh interpreters). Training 35.0 s, pipeline 51.3 s (run 1) / 55.5 s training-inclusive run 2 timings in manifest.

### Outputs
- Local copy `phase_b2_outputs/run1/run/` and `run2/run/`; model `models/direct.json` (421,785 bytes, sha256 `d2a8048d86a9d2e1c9770d4334cffc9290b007fc341d5604fb05cd69bed5e070`), `test_predictions.parquet`, `direct_training_rows.parquet`, `direct_training.json`, `metrics.json`, `run_manifest.json`, `validation_report.json`, `environment.json`, `code_identity.json`.
- Comparison with B1: `phase_b2_outputs/comparison/`; reproducibility: `phase_b2_outputs/reproducibility_run1_vs_run2.json`; report `phase_b2_outputs/PHASE_B2_REPORT.md`.
- Code: `fl/phase_b2_direct_fedxgb/` (code dataset `aya320230201/tax-fraud-direct-phase-b2-code`).

### Results (run 1)
<!-- AUTO:b2_overall -->
<!-- /AUTO:b2_overall -->

### State-level results
<!-- AUTO:b2_states -->
<!-- /AUTO:b2_states -->

### Reproducibility
- 2 fresh Kaggle sessions: `direct.json` byte-identical, predictions max abs difference 0.0, metrics identical, config/data contract/environment identical. Verdict **EXACT_MATCH** (only session identity such as job id, port, pids, log paths and durations differed).
- The B2 Direct AUPRC (0.4874697) and capture@1% (0.3638750) equal the historically verified Direct baseline of 2026-08-23 (0.4874697, 0.3638750) on a different runtime, supporting that the baseline definition was reconstructed faithfully.

### Validation checks
- Stages env, tests, data, contract, smoke, full PASS (core tests 92 passed, 1 skipped; B2 tests 41 passed on Kaggle; 42 locally). Independent validator 12/12 on both runs on Kaggle and locally (incl. model reproduces predictions with max difference 0, operational-audit set, labels/weights, leakage, runtime cleanliness).

### Head-to-head with B1 (CF-FSD minus Direct, same test rows)
- AUPRC +0.0107 (+2.2%), paired tax-unit bootstrap 95% CI [+0.0056, +0.0166]; AUROC -0.0329; Brier +0.0006 (worse); top-5% precision +0.030, F1 +0.026; capture@1% +0.0055, @5% +0.0080; mean state AUPRC +0.0118; worst-state AUPRC +0.0121 (CA 0.4436 -> NY 0.4557); state AUPRC std 0.0447 -> 0.0465 and range 0.108 -> 0.114 (wider); capture@5% std +21%. Cost: 6 vs 1 federated jobs, 262 s vs 51 s, 1.20 MB vs 0.42 MB.
- Per-state AUPRC gains: CA +0.0134, FL +0.0078, IL +0.0181, NY +0.0083, TX +0.0111 (CIs exclude zero for CA, IL, TX only).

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

## Phase B3: Local (x5) and Centralized XGBoost references (IN PROGRESS)

Design (fixed before running): local model per state trained only on that state's audited operational rows (clipped inverse-selection weights with the 97.5th percentile taken over the state's own audited rows, as a single institution cannot see other states' weights); centralized `C_XGB` trained on all 2,360 pooled audited rows with exactly the Direct weights (a non-federated, label-regime-matched reference, not an oracle and not a deployment); plain `xgboost.train`, same parameters and 160 rounds; no oversampling or tuning; states with few positives are reported as such. Local own-state budgets (top 1%/5%) are fractions of that state's test rows. No pooled "overall" metric is computed for the local set.

<!-- AUTO:b3_results -->
<!-- /AUTO:b3_results -->

_B3 narrative sections (reproducibility, validation, interpretation, limitations) are added when the runs complete._

---

## Corrections log
| Date | Previous statement | New evidence | Corrected conclusion |
|---|---|---|---|
| 2026-10-20 | The historical CF-FSD hang (second sequential federated job) was attributed to `fork()` after the parent process had initialised OpenMP via `Booster.predict` between jobs. | Kaggle hang experiment (Python 3.13, `fork` default, XGBoost 3.1.2): the legacy runtime hung on its second job in 6 of 6 trials, **including 3 trials with no parent-side prediction**; the repaired fresh-process runtime had 0 hangs in 3 trials and in the 6-job stress test. | The OpenMP-in-parent explanation is **not supported**. What is established: the legacy fork-based runtime reproducibly hangs on the second job on Kaggle Linux and the repaired fresh-process runtime does not. The precise trigger (for example state left by loading a booster, or gRPC state across `fork`) is not isolated. |
| 2026-10-20 | The earlier smoke check required every process, including the tracker, to exit 0. | The XGBoost 3.1.2 tracker never exits on its own; it is terminated by the runtime after all workers exit 0. | Accept tracker exit 0 or runtime-terminated (SIGTERM) only when all workers exited 0 (and no orphans). |
| 2026-10-20 | The historical runs were presumed WSL2. | Repository evidence: `/mnt/e/...` traceback paths and README commands; XGBoost 3.1.2 Linux library contains the federated server string, the Windows library does not. | Linux userland on a Windows host (WSL) is strongly inferred; WSL1/WSL2 version and `build_info` were never recorded. Phase B1-B3 do not depend on it (Kaggle Linux used). |
| 2026-10-21 | Float64 recomputation of Brier was treated as bit-comparable to the runner's value. | Runners score float32 predictions against int8 labels; float64 arithmetic differs by about 1e-9. | Validators and comparison tools recompute with the stored dtypes. |

## Open items and global limitations
- Single training seed for every method so far; multi-seed replication pending.
- Synthetic data only; no real-data evidence.
- Federation simulated on one machine over unencrypted local gRPC; no secure aggregation, TLS verification or governance workflow tested.
- Code was uncommitted on branch `phase-b1-cf-fsd` during B1-B3; Kaggle runs record code identity through code-dataset hashes (`code_identity.json`, B2 onward).
- No threshold-based overall precision/recall/F1 for any method.

## Change log
| Date | Change |
|---|---|
| 2026-10-21 | Tracker created with B1 and B2 backfilled from frozen artifacts; B3 section opened. |
