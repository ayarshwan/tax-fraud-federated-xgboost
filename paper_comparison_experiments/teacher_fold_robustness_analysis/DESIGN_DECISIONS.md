# Phase B3.6 design decisions (declared before any B3.6 run)

Question: how sensitive are the CF-FSD results to the audit-fold assignment alone?

- **Varied:** only the seed given to `taxsyn_fl.folds.balanced_audit_folds` (K = 5, unchanged algorithm, no replacement).
- **Fixed:** XGBoost training seed 20260819 for all five teachers and the student in every run; dataset, split, 141 features and their order, labels, audit mask, IPW logic, hyper-parameters, 160 rounds, federated runtime, pseudo-target formula (alpha 0.05), evaluation.
- **Fold seeds (declared here and in `configs/b36_fold_seeds.yaml` before any run, none added, dropped or replaced afterwards):** 20260819 (the original B1 fold seed), 20260820, 20260821, 20260822, 20260823. The four extra seeds are the consecutive successors, the same convention as the B3.5 training seeds; they were not chosen with reference to any performance number.
- **Implementation:** `run_fold_seed.py` sets `cfg.seed = 20260819` and wraps the run in the B3.5 `fixed_fold_seed(fold_seed)` context manager, which forces `balanced_audit_folds(..., seed=fold_seed)` for the duration of the run and restores the original function afterwards. Frozen B1 code is untouched.
- **Not rerun:** Direct, Local, Centralized. Direct reference = B3.5 `seed_20260819/direct` (training seed 20260819), the only pairing with a matching training seed; no other pairing is made.
- **Validation per run:** the 13-check B1 validator (Kaggle), the 10-check fold validator `fold_validator.py` (locally), and a post-run independent audit `audit_b36.py` (13 checks).
- **Language:** n = 5 fold seeds; descriptive statistics only (sample standard deviation, ddof = 1); no significance claims.
