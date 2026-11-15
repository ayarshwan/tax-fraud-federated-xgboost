# Phase B3 report: Local (x5) and Centralized XGBoost references

Source of record: `research/analysis/TRACK_B_EXPERIMENT_LOG.md` (section Phase B3). Artifacts: `phase_b3_outputs/runA/run`, `runB/run`, `comparison/`, `reproducibility_runA_vs_runB.json`.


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

_(per-state local, cross-state and centralized tables: see tracker or `comparison/*.csv`)_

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
