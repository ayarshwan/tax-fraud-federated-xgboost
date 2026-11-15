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
