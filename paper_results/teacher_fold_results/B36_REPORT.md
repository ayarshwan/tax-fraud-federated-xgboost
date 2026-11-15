# PHASE B3.6 REPORT: CF-FSD fold-assignment sensitivity

Status: **PASS**. Run date 2026-10-24; Kaggle kernel `aya320230201/foldseed-phase-b36-run` (version 1, tag `run1`); code dataset `aya320230201/tax-fraud-foldseed-phase-b36-code` (133 files). Environment: XGBoost 3.1.2, `USE_FEDERATED=True`, same data dataset as B1-B3.5. All numbers below are copied from `comparison/` (`b36_summary.json`, `fold_seed_results.csv`, ...); descriptive statistics only (n = 5, sample std ddof = 1), no significance claims.

## Design
- Varied: the audit-fold seed only (`balanced_audit_folds`, K = 5, unchanged). Fixed: XGBoost training seed **20260819** for all teachers and the student, and everything else (data, split, 141 features, audit mask, IPW, hyper-parameters, 160 rounds, pseudo-target, evaluation).
- **Fold seeds (pre-declared in `configs/b36_fold_seeds.yaml` before any run):** 20260819 (original B1), 20260820, 20260821, 20260822, 20260823. Recorded in config, `folds_status.json`, every `fold_record.json`, the tracker and this report.
- Not rerun: Direct, Local, Centralized. Direct reference = B3.5 `seed_20260819/direct` (same training seed 20260819): AUPRC 0.4875, Cap@1 0.364, Cap@5 0.596, worst-state AUPRC 0.4436. This particular Direct run is the highest-AUPRC Direct seed in B3.5 (Direct mean 0.4800), so AUPRC gaps versus it are conservative.

## Fold audit
- 5 of 5 runs completed (about 211 s each) and passed the B1 validator (13 checks) and the new fold validator (10 checks): all 2,360 operational audited rows appear exactly once as held out; no row in two folds; none missing; unaudited rows carry the `-1` sentinel; the research/random channel is absent (evidence: audited rows equal `operational_audits_train` = 2,360 in the data contract); stored folds equal a fresh `balanced_audit_folds` recomputation for each fold seed; teacher k never trains on fold k (counts and per-client aggregates); audited base scores equal the excluding teacher's score and unaudited rows equal the mean of teachers; pseudo-target formula reproduced within 1e-6; training seed 20260819 recorded for the run, 25 teachers and 5 students.
- Independent audit `audit_b36.py`: **13/13 PASS** (`comparison/audit_b36.json`): folds for seed 20260819 equal the frozen B1 folds exactly; every fold seed's folds equal their recomputation; a fold seed changes 77.7%-81.9% of audited rows' fold relative to any other fold seed; teacher and student hashes differ across fold seeds (5 distinct each); only the fold assignment differs between runs (configs, contract, hyper-parameters, test key order identical); environment constant; frozen B1/B2 hashes intact; the original-seed run reproduces B3.5's seed-20260819 CF-FSD (same folds, AUPRC difference 5.4e-10, max prediction difference 6.0e-08: federated float-level nondeterminism, not a fold effect).
- Audit defect found and fixed during the review (not a data problem): the auditor expected ordered feature names in the artifacts, which record only the count (141) and `num_feature` of every model; it now checks 141 in the contract and all six models per run, with feature order pinned by identical code and configuration hashes.
- **Composition (identical for every fold seed):** audited rows per fold 474 / 473 / 472 / 471 / 470; positives per fold 13 / 10 / 8 / 8 / 8 (min 8, max 13); the per-state rows and positives per fold are the same for all five seeds (for example CA positives 4/3/3/3/3, FL 2/1/1/1/1). The fold seed therefore changes **which rows** are in each fold (not the counts): the balancing logic fixes the counts, consistent with its round-robin placement.

## Results (CF-FSD, training seed fixed; test years 2024-2025)
| Fold seed | AUPRC | AUROC | Brier | Cap@1 | Cap@5 | Worst-state AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| 20260819 (original) | 0.4982 | 0.7931 | 0.01985 | 0.369 | 0.604 | 0.4557 |
| 20260820 | 0.4932 | 0.8035 | 0.02022 | 0.373 | 0.607 | 0.4523 |
| 20260821 | 0.5108 | 0.8171 | 0.02044 | 0.366 | 0.539 | 0.4689 |
| 20260822 | 0.5129 | 0.8138 | 0.01989 | 0.371 | 0.649 | 0.4723 |
| 20260823 | 0.5156 | 0.8103 | 0.01925 | 0.352 | 0.633 | 0.4750 |
| **mean +/- std** | **0.5061 +/- 0.0099** | 0.8076 +/- 0.0095 | 0.01993 +/- 0.00045 | 0.366 +/- 0.008 | 0.606 +/- 0.042 | 0.4648 +/- 0.0102 |
| min - max | 0.4932 - 0.5156 | 0.7931 - 0.8171 | 0.01925 - 0.02044 | 0.352 - 0.373 | 0.539 - 0.649 | 0.4523 - 0.4750 |

Other: mean state AUPRC 0.5144 +/- 0.0096; state AUPRC std 0.0442 +/- 0.0015; state range 0.1059 +/- 0.0051; per-state AUPRC std across fold seeds CA 0.0108, FL 0.0112, IL 0.0093, NY 0.0095, TX 0.0090; pipeline runtime 188.7 +/- 1.2 s; 6 federated jobs; model bytes 3.11 MB. Top-1% precision/recall/F1 mean 0.999 / 0.302 / 0.464; top-5% 0.343 / 0.508 / 0.409.

## Fold-seed versus training-seed variability (CF-FSD; sample std, n = 5 each)
| Metric | Training-seed std (B3.5, folds fixed) | Fold-seed std (B3.6, training fixed) | Fold / training | Larger source |
|---|---:|---:|---:|---|
| AUPRC | 0.0157 | 0.0099 | 0.63 | training |
| AUROC | 0.0082 | 0.0095 | 1.16 | fold |
| Brier | 0.00032 | 0.00045 | 1.43 | fold |
| Cap@1 | 0.0065 | 0.0085 | 1.30 | fold |
| Cap@5 | 0.0200 | 0.0423 | 2.11 | fold |
| Worst-state AUPRC | 0.0166 | 0.0102 | 0.61 | training |
Ranges: AUPRC 0.0415 (training) vs 0.0224 (fold); Cap@5 0.0433 vs 0.1107. With five values each, ratios are rough; no hypothesis test is made.

## CF-FSD minus Direct (Direct = seed-20260819 reference)
| Fold seed | AUPRC | Cap@1 | Cap@5 | Worst-state AUPRC | AUROC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| 20260819 | +0.0107 | +0.0055 | +0.0080 | +0.0121 | -0.0329 | +0.00063 |
| 20260820 | +0.0057 | +0.0094 | +0.0107 | +0.0087 | -0.0225 | +0.00100 |
| 20260821 | +0.0234 | +0.0022 | -0.0578 | +0.0252 | -0.0089 | +0.00122 |
| 20260822 | +0.0254 | +0.0074 | +0.0529 | +0.0286 | -0.0122 | +0.00067 |
| 20260823 | +0.0281 | -0.0119 | +0.0365 | +0.0314 | -0.0156 | +0.00003 |
| mean (CF-FSD better in) | +0.0187 (5/5) | +0.0025 (4/5) | +0.0100 (4/5) | +0.0212 (5/5) | -0.0184 (0/5) | +0.00071 worse (0/5) |
Brier: positive = CF-FSD worse. Per state, CF-FSD AUPRC exceeds Direct in 24 of 25 (fold seed x state) cells; the exception is FL at fold seed 20260820 (-0.0015). Every CF-FSD AUPRC (minimum 0.4932) and worst-state AUPRC (minimum 0.4523) is above the highest B3.5 Direct value (0.4875; 0.4436). Capture@5% is not: the minimum CF-FSD value (0.539) is below the Direct reference (0.596) and below Direct's highest B3.5 seed (0.630).

## Answers
1. **Sensitivity to fold assignment:** moderate. AUPRC varies by 0.022 across fold seeds (std 0.0099, 2% of the mean), comparable to but smaller than the training-seed spread.
2. **AUPRC advantage over Direct retained:** yes, in 5 of 5 fold assignments (smallest +0.0057, largest +0.0281, mean +0.0187).
3. **Audit-budget metrics stable:** Cap@1 is fairly stable (range 0.352-0.373; CF-FSD above Direct in 4/5). Cap@5 is not: range 0.539-0.649, std 0.042, and at fold seed 20260821 CF-FSD is 0.058 below Direct.
4. **Worst-state stable:** yes: 0.4523-0.4750 (std 0.0102), above Direct in 5/5, and above the best Direct B3.5 seed in every fold assignment.
5. **Degrading partition:** no partition removes the AUPRC or worst-state advantage. Fold seed 20260820 is the least favorable for AUPRC (0.4932) and worst-state (0.4523; FL falls 0.0015 below Direct); fold seed 20260821 is the least favorable for Cap@5 (0.539, below Direct).
6. **Uneven positives:** positives per fold are 13/10/8/8/8 for every fold seed, so held-out positive counts do not vary with the seed (the balanced logic fixes them) while membership does. This count imbalance was therefore not varied here and is a limitation: teacher 0 always holds out 13 positives, teachers 2-4 hold out 8.
7. **Fold versus training variability:** neither dominates. AUPRC and worst-state AUPRC vary more with the training seed (about 1.6x); AUROC, Brier and Cap@1 vary modestly more with the fold assignment (1.2-1.4x); Cap@5 varies much more with the fold assignment (2.1x).
8. **Original B1 fold:** **UNFAVORABLE (mildly)**, not favorable. It ranks 4/5 on AUPRC (0.4982 vs mean 0.5061, 0.8 std below), 5/5 on AUROC (1.5 std below), 4/5 on worst-state AUPRC (0.9 std below), and is typical on Cap@1 and Cap@5. The headline B1 AUPRC was not inflated by a lucky fold; the other four fold seeds average 0.5081 (+0.0099). With n = 5 a rank of 4 of 5 is weak evidence.
9. **Robustness to both sources:** the AUPRC and worst-state advantage over Direct holds under fold variation (5/5, this report) and training variation (5/5, B3.5, same-seed Direct). The two sources were varied one at a time, not jointly (no 5 x 5 grid). The AUROC deficit (0/5 better) and Brier deficit (0/5) also persist; the top-5% capture advantage is not stable.

## Verdict
**PARTIALLY ROBUST.** Robust: AUPRC and worst-state advantage, and CF-FSD's AUROC/Brier disadvantages, across all tested fold assignments. Not robust: capture at the 5% budget (one fold assignment reverses it, and its fold-to-fold spread is twice the training-seed spread) and Cap@1 in one fold assignment. Not shown: statistical significance (n = 5), a joint fold x training grid, other K, other data, or different audit budgets; Direct was not rerun with matching alternative randomness.

## Codex tasks (six; every diff reviewed, all tests run by me: B3.6 55 passed, tracker 19 passed)
| Task | Produced | Review outcome |
|---|---|---|
| A | `run_fold_seed.py`, `b36_config.py`, tests | accepted; test import path (synthetic fixture) fixed by me |
| B | `fold_validator.py`, tests | one real defect: audited OOF base lookup indexed the teacher matrix with swapped axes (`matrix[fold, row]`); fixed by me; the validator then passes 10/10 on the frozen B1 run and all five B3.6 runs |
| K | Kaggle runner, kernel and package builders, tests | accepted; diff against B3.5 inspected |
| D | `aggregate_b36.py`, tests | accepted; Codex also wasted time creating uv virtual environments in the repository root; the two directories (`.tmp-b36-cache`, `.tmp-b36-venv`) are unremovable by me (access denied) and are untracked and outside `fl/` |
| C | `audit_b36.py`, tests | test fixture bug (missing directory) fixed by me; real-data run exposed a wrong spec assumption (feature names are not stored); auditor fixed by me |
| E | tracker tooling extension (B3.6 overview row, integrity checks for the B3.6 section), tests | one test defect (clean mini-tracker test read the real `b36_section.md`) fixed by me; integrity checker 6/6 PASS on the updated tracker |

## Files
`phase_b36_outputs/`: `fold_seed_<S>/` (full B1 run dirs plus `fold_record.json`, `fold_assignment.json`, `fold_validation.json`), `fold_seed_results.{csv,json}`, `fold_composition.csv`, `fold_variability_summary.csv`, `training_vs_fold_variability.csv`, `audit_b36.json`, `comparison/` (also `cf_vs_direct_by_fold.csv`, `original_fold_position.csv`, `b36_summary.json`, `b36_tables.md`, `supplementary_b36.json`), `B36_REPORT.md`, `provenance/`. Code: `fl/phase_b36_fold_sensitivity/`.
