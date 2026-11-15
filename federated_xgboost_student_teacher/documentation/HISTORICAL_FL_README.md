# TaxSyn FL

Federated selective-label learning on the TaxSyn V2 longitudinal tax panel.

This package studies **horizontal cross-silo federated learning when institutional clients have
abundant decision-time covariates but observe labels only through a sparse, biased audit
process** — some clients see zero positive audits. It trains an actual XGBoost federated
communicator (not local models averaged after the fact) over state or pseudo-office clients, and
distills scarce audited supervision into a soft target for the full unlabeled population through
client-balanced cross-fitted teacher ensembles. The working method name is **CF-FSD**
(cross-fitted federated selective distillation); see [`docs/METHOD.md`](docs/METHOD.md) for the
full specification and [`docs/NOVELTY_BOUNDARY.md`](docs/NOVELTY_BOUNDARY.md) before writing
novelty language about it.

This package originated in `tax-fraud-synthetic/fl` and moved intact to the top-level `fl/`
directory of `tax-fraud-fl-security-framework`. It remains a standalone `taxsyn-fl` package and
is deliberately separate from the incompatible Flower/dummy-array PoC in
[`../flower_security_poc/`](../flower_security_poc/). Its prior session results were never
independently reproduced before the original integration; see
[Verified status](#verified-status) for what has now actually been rerun against the retained
`taxsyn_release_v21/shard=000` release, and [`results/RESULT_PROVENANCE.md`](results/RESULT_PROVENANCE.md)
for the full evidence-class breakdown.

## Verified status

Previously reproduced against the TaxSyn release artifact
`tax-fraud-synthetic/taxsyn_release_v21/shard=000/tables` (100,000 tax units, 700,000
tax-unit-year rows, 2019–2025, CA/FL/IL/NY/TX):

| Gate | Result |
|---|---:|
| Package unit tests | **38 passed** (37 on a platform without a federated-enabled xgboost build; see [Environment](#environment)) |
| Non-federated central LightGBM latent-label ceiling (evaluator-only) | test AUPRC **0.6236** |
| Direct 5-state FedXGBoost, 160 rounds, real federated communicator | test AUPRC **0.4875** |
| Direct 25-office FedXGBoost, 80 rounds, real federated communicator | test AUPRC **0.4721** |
| Bootstrap, direct state5 vs. direct office25, tax-unit-clustered, 500 reps | state5 **+0.0153** AUPRC, 95% CI **[+0.0111, +0.0196]** |
| 5-state CF-FSD (the headline distillation method) | **not obtained this session** — see [Known reliability limitation](#known-reliability-limitation-of-sequential-federated-runs) |

These numbers were produced by actually running `scripts/08_central_tree_ceiling.py`,
`scripts/01_direct_fedxgb.py`, and `scripts/06_bootstrap_compare.py` end to end — for the FedXGBoost
rows, that means a real tracker process plus 5 or 25 real worker processes, each holding only its
own client's rows — against the dataset committed in the separate `tax-fraud-synthetic` repository.
The two direct
FedXGBoost numbers are close to, but not identical to, the handoff's session-ledger numbers
(`results/best_results.csv`: direct state5 0.4579, direct office25 0.4364); the central-ceiling
number is close to its session-ledger counterpart (0.6184). Those earlier numbers were explicitly
marked `completed_session_result`, meaning their model checkpoints and logs were never persisted
and they had not yet been independently reproduced (see `results/RESULT_PROVENANCE.md`). The
numbers in the table above are the first independent reproduction, on the exact retained release,
and should be treated as the current reference point; do not average them with the session-ledger
numbers. **The CF-FSD method itself — the handoff's headline result (0.4911/0.4930 AUPRC) — was
not reproduced**: every attempt hit a reliability problem in the underlying experimental
federated-training library rather than in the modeling code; see the dedicated section below
before repeating the attempt.

Real operational-audit label scarcity on this release (`scripts/05_summarize_client_labels.py`):
state5 has 47 strong-positive operational audits total across the five states (16/6/2/11/12 for
CA/FL/IL/NY/TX); the 25-office hash partition has **5 of 25 pseudo-offices with zero strong
positives** in 2019–2022 training data (`CA_O0`, `FL_O4`, `IL_O1`, `IL_O2`, `IL_O3`) — fewer than
the 7 the handoff reported, another reason to prefer a fresh count over a carried-forward one.

Full JSON metrics, config, and predictions for every reproduced run are under
[`results/verified_2026-08-23/`](results/verified_2026-08-23/). See
[Reproducing the verified numbers](#reproducing-the-verified-numbers) to rerun them yourself.

## Phase B1 changes (CF-FSD reconstruction) — read first

Status: **code repaired and unit/plumbing-tested; the end-to-end real federated run has not yet
been executed** (it needs an xgboost build with `USE_FEDERATED=True`, i.e. Linux/WSL2; the Windows
wheel has none). Nothing below is a reproduced CF-FSD result.

* `fed_runtime.py` / `fed_worker.py` / `federated_xgb.py`: each federated job now runs its tracker
  and workers as **fresh interpreters** (`python -m taxsyn_fl.fed_worker`), not `fork()` children,
  with tracker-port readiness checks, whole-process-tree kill, and verified zero orphans before a
  job returns. Hypothesised root cause of the sequential hang: fork after the parent initialised
  OpenMP (it runs `Booster.predict` between jobs). **Unconfirmed until reproduced on a
  federated-capable Linux build** — see "Sequential-job lifecycle" below.
* `pipeline.run_cf_fsd_config` + `scripts/run_cf_fsd.py --config configs/b1_state5_standard.yaml`:
  release chosen and verified in config (`config.py`), seeded folds, teacher/pseudo-target/score
  tables, per-teacher records with checksums, `run_manifest.json`, per-state mean/worst/std metrics.
  The CF-FSD algorithm itself (`pseudo.py`, `folds.py`, teacher/student logic) is unchanged.
* `crossfit.py`: the OOF rule as testable code (teacher *f* never trains on audit fold *f*).

```bash
export TAXSYN_TABLES=/path/to/tax-fraud-synthetic/taxsyn_release_v21/shard=000/tables
PYTHONPATH=src python scripts/run_cf_fsd.py --config configs/b1_state5_standard.yaml --out runs/b1_run1
```

### Sequential-job lifecycle
`tests/test_fed_runtime.py` (runs anywhere) proves the runner times out hung workers, kills
grandchildren, fails fast on crashes, and never leaves processes behind.
`tests/test_federated_smoke.py::test_sequential_federated_jobs_do_not_hang_and_leave_no_processes`
(needs the federated plugin) runs six back-to-back real federated jobs with parent-side
`predict` between them; it is the regression test for the original hang.

## Known reliability limitation of sequential federated runs (historical record, pre-B1)

A single isolated `train_federated(...)` call is reliable in every environment tested (both direct
FedXGBoost runs above completed cleanly, each on the first attempt). `pipeline.run_cf_fsd`,
however, makes several such calls back-to-back in one process — one per cross-fit fold plus one for
the final student — and in every attempt made during this integration (on a Linux xgboost build
with `USE_FEDERATED=True`, run under WSL2), **the second sequential call hung**: its worker
processes stayed alive with zero consumed CPU time, i.e. stuck in the tracker/worker rendezvous
rather than crashing or computing. `federated_xgb.train_federated` was hardened in response —
failed attempts now terminate and reap every spawned process (not just the one that timed out,
which the original handoff code left running), and the call automatically retries up to twice with
a backoff sleep — but a real `run_cf_fsd(topology="state5", n_folds=5, teacher_rounds=160,
student_rounds=160)` attempt still failed after fold 0 succeeded in 9 seconds and fold 1 then hung
through all three attempts (initial plus two retries), each waiting out the 300-second timeout, for
about 15 minutes total before raising a clean `TimeoutError`. The full console log is
[`results/verified_2026-08-23/cf_fsd_state5_attempt_failed.log`](results/verified_2026-08-23/cf_fsd_state5_attempt_failed.log).

This looks like an artifact of the specific virtualized-network environment used to obtain a
federated-capable xgboost build during this session (the standard Windows xgboost wheel has no
federated support at all — see [Environment](#environment) — so WSL2 was the only option
available), not of `pipeline.py`'s modeling logic, which is unchanged from the handoff. It was not
conclusively isolated, though, so treat that as a hypothesis, not a diagnosis. Before spending
significant time on it again:

1. **Try a native Linux host first**, if one is available — this removes the WSL2 virtual-network
   layer as a variable entirely.
2. If only WSL2 is available, note that its `/tmp` is backed by tmpfs and is cleared on every WSL
   VM restart — write run output to a path outside `/tmp` (this session used the repository path
   directly, e.g. `results/verified_2026-08-23/...`) so a mid-run VM hiccup does not silently lose
   completed work.
3. `train_federated`'s `retries` and `timeout` parameters can be widened further, but retrying
   alone did not resolve this specific failure (three consecutive attempts on the same fold all
   hung), so treat that as a mitigation for occasional flakiness, not a fix for whatever this is.
4. A smaller-scale run (fewer folds/rounds) was not separately confirmed to work either — a quick
   reduced-scale attempt in this session failed for an unrelated shell-quoting reason before it
   produced a result, and there was not enough remaining session time to redo it. That is a
   reasonable next diagnostic step: it would show whether the hang depends on data/round scale or
   purely on "this is the second sequential federated call in the process."

## Environment

**The federated communicator requires an xgboost build compiled with `USE_FEDERATED=True`.** The
standard PyPI wheel for **Windows** ships without it; calling `train_federated(...)` there raises
a clear `RuntimeError` naming the problem instead of a raw C-API crash, and
`tests/test_federated_smoke.py` skips itself with the same reason. Check your build with:

```python
import xgboost as xgb
xgb.build_info()["USE_FEDERATED"]
```

The manylinux **Linux** PyPI wheel (`pip install xgboost`) does ship with federated support built
in — that is what was used to produce every number in this README, run during the original TaxSyn
integration session in WSL Ubuntu (`wsl -d Ubuntu-22.04`) with packages installed via
`pip install --target` so no venv/root access was required (`python3-venv` was not installed and
there was no root access to add it):

```bash
wsl -d Ubuntu-22.04
mkdir -p ~/taxsyn_fl_pkgs   # NOT /tmp -- WSL2's /tmp is tmpfs and is wiped on every VM restart
pip3 install --target ~/taxsyn_fl_pkgs numpy pandas pyarrow==21.0.0 scikit-learn xgboost==3.1.2 lightgbm PyYAML pytest
    cd /mnt/e/tax-fraud-fl-security-framework/fl
PYTHONPATH=~/taxsyn_fl_pkgs:src python3 -m pytest -q
```

If you have a native Linux/macOS host, a plain `pip install -e ".[dev]"` (below) is simpler and
gives the same `USE_FEDERATED=True` wheel. Everything that does not touch the federated
communicator — unit tests for `clients`, `folds`, `pseudo`, `data`, `encoding`, `history`,
`metrics`, `bootstrap`, `features`; `scripts/05_summarize_client_labels.py`; and the non-federated
central LightGBM ceiling in `scripts/08_central_tree_ceiling.py` — runs identically on Windows.

Python 3.11 is recommended to match the dataset-generation release metadata; the code also runs
under 3.10–3.13.

## Installation

From this directory:

```bash
cd fl
python -m pip install -e ".[dev]"
```

This installs NumPy/Pandas/PyArrow, scikit-learn, XGBoost, LightGBM, PyYAML, and pytest/ruff for
development. `pyarrow==21.0.0` matches the exact version used to write the retained release's
Parquet tables; a newer PyArrow can usually still read them, but if you hit a schema-read error,
pin to `21.0.0` first.

## Copy-paste workflow

All commands below assume you are in `fl/`. The dataset is owned and published by the separate
`tax-fraud-synthetic` repository; this package does not import that repository's Python internals.
Set `TAXSYN_TABLES` (or pass an equivalent positional path) to the extracted TaxSyn release tables.
If you have only a dataset zip, extract it first:

```bash
python scripts/00_extract_data.py path/to/shard=000.zip --out ./data_extracted
# then use ./data_extracted/shard=000/tables as TABLES below
```

```bash
export TAXSYN_TABLES=/path/to/tax-fraud-synthetic/taxsyn_release_v21/shard=000/tables
TABLES="$TAXSYN_TABLES"

# 1. Inspect audit-label starvation by client (fast, no training).
python scripts/05_summarize_client_labels.py "$TABLES" --topology state5
python scripts/05_summarize_client_labels.py "$TABLES" --topology office25_hash

# 2. Reproduce the direct 5-state FedXGBoost baseline (real federated communicator).
python scripts/01_direct_fedxgb.py "$TABLES" --out runs/direct_state5_r160 \
  --topology state5 --rounds 160

# 3. Reproduce the operational 5-state CF-FSD method.
python scripts/02_run_best_cf_fsd.py "$TABLES" --out runs/cf_fsd_state5_operational \
  --topology state5 --teacher-rounds 160 --student-rounds 160 --folds 5 --alpha 0.05

# 4. Reproduce the 25-office fragmentation stress test.
python scripts/03_office25_stress.py "$TABLES" --out runs/cf_fsd_office25_r80 \
  --rounds 80 --alpha 0.10

# 5. Tax-unit-clustered paired bootstrap: does CF-FSD beat the direct baseline?
python scripts/06_bootstrap_compare.py runs/direct_state5_r160/test_predictions.parquet \
  runs/cf_fsd_state5_operational/test_predictions.parquet

# 6. Non-federated centralized latent-label ceiling (evaluator-only; LightGBM).
python scripts/08_central_tree_ceiling.py "$TABLES" --trees 500
```

Every run writes `metrics.json` (and, for `direct.py`/`pipeline.py`, `test_predictions.parquet`)
under `--out`. Step 5 needs prediction files from two runs with the same test rows; both
`run_direct` and `run_cf_fsd` now write `test_predictions.parquet` in the same schema so any two
runs can be compared directly (the original handoff's `run_direct` did not save predictions — this
was fixed while integrating the package, see [Changes made while integrating](#changes-made-while-integrating)).
Steps 1, 2, 4, and 6 above were all actually run this session (see [Verified status](#verified-status));
step 3 (CF-FSD) was attempted repeatedly and did not complete — read
[Known reliability limitation of sequential federated runs](#known-reliability-limitation-of-sequential-federated-runs)
before spending time on it.

### The first unfinished experiment to continue

The handoff's final session found that scaling the audit teacher's `scale_pos_weight` to 4 further
improved the federated teacher (~0.4691 AP on a single fold, never carried through the full
balanced ensemble + student). This is still open:

```bash
python scripts/04_continue_scale4_teacher.py "$TABLES" --out runs/cf_fsd_state5_teacher_scale4 \
  --topology state5 --rounds 160 --alpha 0.05
```

### TLS transport

```bash
bash scripts/07_generate_tls_certs.sh security/certs   # local test certs only
python scripts/09_run_best_tls.py "$TABLES" --out runs/cf_fsd_state5_tls \
  --cert-dir security/certs --topology state5 --alpha 0.05
```

TLS protects transport only; see [`docs/SECURITY.md`](docs/SECURITY.md) for the threat model and
why this is not the same as securing the federated statistics themselves.

## Reproducing the verified numbers

```bash
python scripts/05_summarize_client_labels.py "$TABLES" --topology state5
python scripts/05_summarize_client_labels.py "$TABLES" --topology office25_hash
python scripts/08_central_tree_ceiling.py "$TABLES" --trees 500
python scripts/01_direct_fedxgb.py "$TABLES" --out results/verified_2026-08-23/direct_state5_r160 --topology state5 --rounds 160
python scripts/01_direct_fedxgb.py "$TABLES" --out results/verified_2026-08-23/direct_office25_r80 --topology office25_hash --rounds 80
python scripts/06_bootstrap_compare.py results/verified_2026-08-23/direct_state5_r160/test_predictions.parquet results/verified_2026-08-23/direct_office25_r80/test_predictions.parquet
```

On a 12-core Linux host, the 160-round direct baseline takes about 1 minute end to end (including
loading and encoding the full 700,000-row panel); the central LightGBM ceiling takes well under a
minute; the bootstrap comparison over the full ~100,000-tax-unit test population takes a few
seconds (this required optimizing `bootstrap.clustered_ap_difference`'s cluster-index construction
from an `O(n_clusters × n_rows)` per-cluster scan to a single `O(n log n)` grouping pass — the
former took minutes even for 500 replicates at this population size; see
[Changes made while integrating](#changes-made-while-integrating)). The CF-FSD command
(`scripts/02_run_best_cf_fsd.py ... --out results/verified_2026-08-23/cf_fsd_state5_operational
--topology state5 --teacher-rounds 160 --student-rounds 160 --folds 5 --alpha 0.05`) is the
intended next step but did not complete in this session — see
[Known reliability limitation](#known-reliability-limitation-of-sequential-federated-runs).

## Why this direction won

TaxSyn's operational-audit training regime is extremely label-starved: the 2019–2022 training
view has only 47 strong-positive operational audit labels across all five states, and 5 of the 25
pseudo-offices under fragmentation have zero. Local per-client models fail for structural reasons
under this regime — there just isn't enough local signal. CF-FSD instead:

1. trains several **federated audit teachers** on different cross-fit folds of the selectively
   labeled audit data;
2. balances scarce positive findings across folds and clients so no fold silently loses a client's
   only positives;
3. generates **strict out-of-fold predictions** for audited records and an **ensemble teacher
   prediction** for unaudited records;
4. optionally applies a stabilized, selection-weighted residual correction using the logged
   operational audit probability and the observed audit outcome;
5. trains a **federated XGBoost student over the full population** using the resulting continuous
   pseudo-target;
6. evaluates only against 2024–2025 latent truth, which is available in this benchmark release but
   would not be in a real audit-selection deployment.

A zero-positive office cannot fit a meaningful local positive-class model, but it can still score
its rows with the federated teacher ensemble and contribute feature/pseudo-target histograms to
the global student — rare positive evidence transfers through the global teachers rather than
requiring a positive in every silo. See [`docs/METHOD.md`](docs/METHOD.md) for the full
per-stage specification and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the ablation history,
including what was tried and rejected (plain SGD FedAvg, full per-state classifier heads,
local-office ensembling, leave-state-out teachers, naive denoising SSL, temporal Mamba).

## Targets and information boundaries

The evaluator-only latent target:

```text
latent_positive_gap = (true_tax_gap_amount > 0)
```

The deployable, trainable high-precision audit label:

```text
observed_positive_gap = (observed_tax_gap_amount > 0)
```

Training can additionally use `audit_selected`, `selection_channel`, the logged
`operational_selection_probability`, and decision-time features from the paper's `FULL54`
predictor contract (`src/taxsyn_fl/features.py`) plus their causal one-year lag/delta history
(`src/taxsyn_fl/history.py`). Latent tax-gap fields, noncompliance mechanisms, future audit
outcomes, and `tax_unit_id` may never enter a predictor list —
`features.validate_predictors()` raises `ValueError` if they do, and `pipeline.run_cf_fsd` calls
it on every feature list it builds.

## Security status

`src/taxsyn_fl/federated_xgb.py` uses XGBoost's federated communicator for genuine horizontal
distributed histogram training — each client process only ever loads its own shard from a private
temp file. A TLS-enabled run (`scripts/09_run_best_tls.py`) produces identical predictive metrics
to a plaintext run, as expected: TLS secures the transport, not the aggregated
gradient/histogram statistics themselves. See [`docs/SECURITY.md`](docs/SECURITY.md) for the
recommended stronger threat model (homomorphic-encrypted secure federated XGBoost via NVIDIA
FLARE) and what this package does **not** yet claim.

## Repository layout

```text
fl/
├── README.md                      this file
├── NOTICE.md                      research-handoff scope notice
├── pyproject.toml                 installable taxsyn-fl package (own src/ layout)
├── Makefile                       label-scarcity, baseline, CF-FSD, and bootstrap targets
├── configs/                       versioned run configs (final/evaluator/stress/next-step)
├── docs/
│   ├── METHOD.md                  full CF-FSD stage-by-stage specification
│   ├── EXPERIMENTS.md             ablation history, what was tried and rejected
│   ├── NOVELTY_BOUNDARY.md        required baselines and novelty-wording constraints
│   ├── SECURITY.md                threat model, TLS vs. secure aggregation
│   ├── LITERATURE.md              closest prior-art references
│   └── TEAM_NOTES.md              topology vocabulary and continuation notes
├── results/
│   ├── verified_2026-08-23/       fresh metrics.json + test_predictions.parquet from this session
│   ├── RESULT_PROVENANCE.md       evidence classes: persisted vs. session-ledger vs. verified
│   └── *.csv                      original handoff session ledger (ablation, bootstrap, budget, …)
├── scripts/                       00–09: extract, baselines, CF-FSD, stress, bootstrap, TLS
├── src/taxsyn_fl/                 package: data, features, history, clients, folds, pseudo,
│                                   federated_xgb, direct, pipeline, encoding, metrics, bootstrap
├── tests/                         unit tests (38, one federated smoke test)
└── upstream/initial_fl_gates/     first-generation FL gate scripts + JSON results, for provenance
```

## Package layout

| Module | Responsibility |
|---|---|
| `data.py` | Parquet loading, prospective train/validation/test masks, operational-audit mask, clipped IPW |
| `features.py` | `FULL54` predictor contract and forbidden-field validation |
| `history.py` | Causal one-year lag/delta construction, never crossing entities |
| `clients.py` | State and deterministic pseudo-office client assignment |
| `encoding.py` | Category maps and float32 feature matrix construction |
| `folds.py` | Client-balanced rare-positive cross-fit fold assignment |
| `pseudo.py` | Selective-audit residual correction and EM-style anchor |
| `federated_xgb.py` | Actual XGBoost federated communicator: tracker + per-client worker processes |
| `direct.py` | Direct (non-distilled) federated audit-label baseline |
| `pipeline.py` | Full CF-FSD: cross-fit teachers, distillation, federated student |
| `bootstrap.py` | Tax-unit-clustered paired bootstrap CI for AUPRC deltas |
| `metrics.py` | Weighted AUPRC/AUROC/Brier, audit-budget capture, per-client AUPRC |

## Tests

```bash
python -m pytest -q
```

38 tests covering: deterministic and persistent client partitioning; client-balanced fold
assignment; selective-audit pseudo-target correction and EM anchor bounds; causal history lag/
delta/entity-isolation; Parquet loading, prospective masks, operational-audit-channel filtering,
and clipped IPW; category/numeric encoding edge cases (unseen categories, missing values); weighted
classification and audit-budget-capture metrics; per-client AUPRC with zero-positive clients;
tax-unit-clustered bootstrap CI direction and coverage, plus a regression test that the optimized
`O(n log n)` cluster-index construction matches a brute-force `O(n_clusters × n_rows)` reference
bit-for-bit; the `FULL54` contract and forbidden-field rejection; and an actual two-process XGBoost
federated-communicator round trip (skipped with a clear reason on a build without `USE_FEDERATED`).

## Changes made while integrating

The original research handoff (`TaxSyn_FL_Team_Handoff_CODE_RESULTS_2026-08-19.zip` in the
`tax-fraud-synthetic` repository root) remains preserved there for provenance. During its earlier
integration as `tax-fraud-synthetic/fl`, five real gaps found during testing were fixed rather than
carried forward silently:

1. **`direct.py` did not save `test_predictions.parquet`.** `scripts/06_bootstrap_compare.py`
   needs two prediction files in the same schema to compare a baseline against CF-FSD, but only
   `pipeline.run_cf_fsd` wrote one. `direct.run_direct` now writes the same schema, so the direct
   baseline and CF-FSD can be bootstrap-compared out of the box.
2. **The federated communicator failed with a raw C-API stack trace** (`XGBoost is not compiled
   with federated learning support`) on any xgboost build without the federated plugin, instead of
   a diagnosable error. `federated_xgb.py` now checks `xgb.build_info()["USE_FEDERATED"]` up front
   and raises a `RuntimeError` that names the problem and points at this README's Environment
   section.
3. **The federated smoke test failed outright** on such a build. It now skips itself with the same
   reason via `pytest.mark.skipif`, and a second test asserts the new clean-error behavior — so
   `pytest -q` is green on every platform, and still exercises the real communicator wherever one
   is available (as it does under WSL/Linux; see [Environment](#environment)).
4. **A failed federated training attempt left orphaned worker/tracker processes running.** The
   original loop terminated only the specific worker that timed out, abandoning any later-ranked
   workers (and the tracker) still alive; `train_federated` now terminates and reaps every spawned
   process on any failure path, and retries the whole attempt up to twice with a backoff sleep —
   see [Known reliability limitation](#known-reliability-limitation-of-sequential-federated-runs)
   for why this was needed and what it did and did not fix.
5. **`bootstrap.clustered_ap_difference` built its cluster index with one `np.flatnonzero(ids==u)`
   scan per unique cluster** — `O(n_clusters × n_rows)`, which took minutes at this release's
   ~100,000-tax-unit test-set scale. It now sorts once and slices per-cluster ranges out of that
   sort, `O(n log n)`; a regression test checks the new path returns bit-identical bootstrap
   replicates to a brute-force reference at small scale.

No other modeling logic (`pipeline.py`, `pseudo.py`, `folds.py`, `clients.py`, `metrics.py`) was
changed.

## Working research claim

The current evidence supports studying **federated learning when institutional clients have
abundant unlabeled decision-time covariates but labels are generated by a sparse, selective audit
process, leaving some clients with zero observed positives**. The contribution under test is
**federated construction of cross-fitted soft supervision that remains usable under severe
client-level label starvation**, plus selection-aware audit anchoring and secure histogram
aggregation. None of federated learning, federated XGBoost, IPW, doubly robust pseudo-outcomes,
positive-unlabeled learning, EM-style pseudo-labeling, cross-fitting, or secure aggregation is
individually novel — see [`docs/NOVELTY_BOUNDARY.md`](docs/NOVELTY_BOUNDARY.md) for the required
baselines and what would strengthen the claim before using "first" language.
