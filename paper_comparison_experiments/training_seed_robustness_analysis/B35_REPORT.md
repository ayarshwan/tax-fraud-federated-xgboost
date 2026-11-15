# B3.5 report: Multi-Seed Training Robustness

Record of truth: `research/analysis/TRACK_B_EXPERIMENT_LOG.md` (section Phase B3.5). Data tables: `phase_b35_outputs/*.csv`, `comparison/b35_tables.md`.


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

### Outputs
- `phase_b35_outputs/seed_<S>/{direct,cf_fsd,b3}/` (each with `models/`, predictions parquet, `metrics.json`, `run_manifest.json`, `validation_report.json`) and `seed_record.json` per seed; summaries in `phase_b35_outputs/`: `seed_sensitivity_report.json`, `seed_results.{csv,json}`, `summary_statistics.csv`, `paired_seed_differences.csv`, `local_federated_seed_stability.csv`, `comparison/` (also `paired_vs_centralized.csv`, `rank_stability.csv`, `variability_vs_effect.csv`, `frozen_equivalence.json`, `seed_status.json`, `b35_tables.md`), report `phase_b35_outputs/B35_REPORT.md`. Code `fl/phase_b35_multiseed_xgb/`.

### Results across seeds (sample standard deviation, n = 5)
| Model (5 seeds, mean +/- sample std) | AUPRC | AUROC | Brier | Cap@1 | Cap@5 | Worst-state AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| G_XGB_DIRECT | 0.4800 +/- 0.0060 | 0.8272 +/- 0.0019 | 0.01950 +/- 0.00034 | 0.356 +/- 0.007 | 0.588 +/- 0.040 | 0.4332 +/- 0.0076 |
| G_XGB_CF_FSD | 0.5036 +/- 0.0157 | 0.8051 +/- 0.0082 | 0.01990 +/- 0.00032 | 0.364 +/- 0.007 | 0.624 +/- 0.020 | 0.4616 +/- 0.0166 |
| C_XGB | 0.4787 +/- 0.0091 | 0.8285 +/- 0.0026 | 0.01986 +/- 0.00037 | 0.360 +/- 0.009 | 0.564 +/- 0.028 | 0.4285 +/- 0.0060 |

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
