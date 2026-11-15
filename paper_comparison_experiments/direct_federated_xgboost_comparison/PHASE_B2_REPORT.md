# Phase B2: Direct Federated XGBoost vs CF-FSD (same data, same protocol)

**G_XGB_DIRECT**: `phase_b2_outputs/run1/run/models/direct.json` (identical in run 2).
**Comparison**: `phase_b2_outputs/comparison/direct_vs_cf_fsd_comparison.{json,csv}`.
**Reproducibility**: `phase_b2_outputs/reproducibility_run1_vs_run2.json`.

## Setup (held identical)
Release `release_f5259db6d22eca02` (taxsyn_release_v21), five state clients, train 2019-22 (400,000) / validation 2023 (100,000) / test 2024-25 (200,000),
141 features, same operational-audit definition (2,360 audited rows, 47 positives), same hyper-parameters, seed 20260819, 160 rounds,
Kaggle Linux, Python 3.13.15, XGBoost 3.1.2 with `USE_FEDERATED=True`, same fresh-process federated runtime.
Direct trains on the 2,360 audited rows with the observed audit label and clipped inverse-selection weights (historical `run_direct` semantics;
see `DIRECT_DEFINITION.md`). CF-FSD is the frozen Phase B1 run1.
All fairness preconditions passed (release, split counts, feature count, ordered test keys, clients, audit counts, XGBoost build, seed).
Feature-name / train-key / test-key hashes were verified in B2 against values derived from the frozen B1 outputs.

## Direct baseline results (run 1 = run 2)
AUPRC 0.48747, AUROC 0.82597, Brier 0.01922. Top 1%: P 0.994, R 0.311, F1 0.473, capture 0.364. Top 5%: P 0.298, R 0.490, F1 0.371, capture 0.596.
State AUPRC: CA 0.4436, FL 0.4970, IL 0.5518, NY 0.4477, TX 0.5385; mean 0.4957, worst 0.4436 (CA), std 0.0447, range 0.1081.
Training 35.0 s (one federated job), pipeline 51.3 s, model 421,785 bytes, 160 trees. Independent validator: 12/12 checks, on Kaggle and again locally.
Sanity: Direct reproduces the historically verified Direct number (AUPRC 0.487470, capture@1% 0.363875) obtained months earlier on a different runtime.

## Reproducibility
`EXACT_MATCH`: direct.json byte-identical, predictions max abs difference 0.0, metrics identical, config/data contract/environment identical,
model size identical. Only session identity (job id, port, pids, log paths, durations) differs.

## Head-to-head (CF-FSD minus Direct)
| Measure | Direct | CF-FSD | Diff | Rel. |
|---|---|---|---|---|
| AUPRC | 0.48747 | 0.49821 | +0.01074 | +2.2% |
| AUROC | 0.82597 | 0.79307 | -0.03290 | -4.0% |
| Brier (lower better) | 0.01922 | 0.01985 | +0.00063 | +3.3% |
| Top 1% precision / recall / F1 | 0.994 / 0.311 / 0.473 | 1.000 / 0.303 / 0.465 | +0.006 / -0.007 / -0.008 | |
| Capture@1% | 0.3639 | 0.3694 | +0.0055 | +1.5% |
| Top 5% precision / recall / F1 | 0.298 / 0.490 / 0.371 | 0.328 / 0.501 / 0.397 | +0.030 / +0.011 / +0.026 | +10% / +2% / +7% |
| Capture@5% | 0.5964 | 0.6043 | +0.0080 | +1.3% |
| Mean state AUPRC | 0.4957 | 0.5075 | +0.0118 | +2.4% |
| Worst-state AUPRC | 0.4436 (CA) | 0.4557 (NY) | +0.0121 | +2.7% |
| State AUPRC std / range | 0.0447 / 0.1081 | 0.0465 / 0.1140 | +0.0018 / +0.0058 | +4% / +5% |
| Capture@5% worst state | 0.5361 (NY) | 0.5327 (NY) | -0.0033 | |
| Capture@5% std | 0.0610 | 0.0738 | +0.0129 | +21% |
| Federated jobs | 1 | 6 | +5 | |
| Training rows | 2,360 | 400,000 | | |
| Pipeline time | 51 s | 262 s | 5.1x | |
| Model size | 0.42 MB | 1.20 MB | 2.9x | |

Paired tax-unit-clustered bootstrap (500 reps, seed 20260819) of AUPRC, CF-FSD minus Direct:
overall +0.0109, 95% CI [+0.0056, +0.0166]. By state: CA +0.0134 [+0.0031, +0.0240], IL +0.0181 [+0.0020, +0.0361], TX +0.0111 [+0.0002, +0.0216]
(excluding zero); FL +0.0078 [-0.0086, +0.0232] and NY +0.0083 [-0.0053, +0.0243] (including zero).

## Interpretation
1. **Global ranking.** Mixed. CF-FSD wins on AUPRC (+0.011, CI above zero) but loses clearly on AUROC (-0.033). CF-FSD concentrates risk better at the top of the list; Direct orders the whole population better.
2. **Worst state.** Worst-state AUPRC improves by +0.012, but the worst state changes (CA for Direct, NY for CF-FSD), and the per-state intervals for FL and NY include zero.
3. **Disparity.** It does not shrink. AUPRC std and range rise by about 4-5%, and capture@5% dispersion rises by about 21%. Gains are larger in the stronger states (IL, CA).
4. **Audit budget.** Gains are small: capture +0.006 at 1% and +0.008 at 5%. The clearer gain is top-5% precision (+0.030) and F1 (+0.026). At 1%, Direct is already near-perfect (0.994).
5. **Calibration.** Neither method is explicitly calibrated; Direct has the lower Brier (0.0192 vs 0.0199). CF-FSD outputs a regression on pseudo-targets, not a probability.
6. **Cost.** 6 federated jobs instead of 1, 5.1x the pipeline time, 2.9x the model size, and a more complex pipeline with more places to leak labels (guarded by the checks).
7. **Is it worth it?** On this evidence the improvement is statistically detectable but small (about +2% relative AUPRC) and comes with worse AUROC, Brier and capture dispersion. It does not justify the added complexity on its own. It does show that unaudited records carry usable signal.

## Limits of this comparison
One training seed per method (the bootstrap measures test-set sampling, not training randomness); synthetic data; 47 positive audit labels drive both methods;
no overall threshold-based precision/recall/F1 (neither pipeline selects a threshold without tuning on evaluator-only labels, so top-k metrics are reported);
CF-FSD hyper-parameters (alpha 0.05, 5 folds) were not tuned and Direct was not tuned.
Historical numbers are not used as evidence of improvement.
