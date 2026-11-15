# Local and Centralized XGBoost Comparison (Phase B3)

This experiment adds two reference topologies around the federated methods: five
isolated state models and one pooled centralized model.

## Questions

1. Does sharing model statistics through federation beat training each state alone?
2. How close is direct federation to a pooled model trained on the same labels?
3. Does CF-FSD provide a meaningful gain beyond both references?
4. Are gains consistent across states with very different positive-label counts?

## Compared systems

| System | Data access | Purpose |
| --- | --- | --- |
| Five Local models | Each model sees only its state's audited rows | No-communication baseline |
| Direct federated | States keep rows separate and train one shared model | Federated baseline |
| CF-FSD | Federated teachers plus full-population student | Primary method |
| Centralized | One process sees all pooled audited rows | Label-matched pooled reference |

Audited rows/positives are CA `744/16`, FL `432/6`, IL `248/2`, NY `395/11`, and
TX `541/12`. This is why isolated local learning is expected to be fragile,
especially in IL and NY.

## Code and checks

| Path | Purpose |
| --- | --- |
| `run_b3.py` | Command-line entry point |
| `local_central_b3.py` | Train five local models and one centralized model |
| `b3_config.py` | Strict configuration loader |
| `configs/b3_local_central_state5_standard.yaml` | Frozen B3 configuration |
| `validate_b3.py` | Independent artifact and metric validator |
| `compare_b3.py` | Assemble all-model, state, cross-state, and gap tables |
| `compare_repro_b3.py` | Compare two fresh B3 sessions |
| `tests/` | Local/central training, comparisons, validation, and Kaggle tooling |
| `kaggle/` | Frozen execution and packaging helpers |

The local models use state-specific inverse-selection-weight caps because one state
cannot inspect another state's weights. The centralized and Direct models use the
pooled audited-weight cap. All other model settings are aligned.

## Main result

The five Local models achieved mean own-state AUPRC **0.2778**; NY was only
**0.0472**. Direct federated XGBoost achieved pooled AUPRC **0.4875** and mean
state AUPRC **0.4957**. CF-FSD achieved **0.4982** and **0.5075**. The centralized
reference achieved pooled AUPRC **0.4921** and mean state AUPRC **0.5030**.

Federation beat the corresponding Local model in every state. Direct and
Centralized were very close, showing that the federated training mechanism itself
did not impose a large AUPRC penalty under this protocol. CF-FSD was best on the
headline AUPRC measures, but it was slower and did not dominate AUROC or Brier.

Two fresh B3 sessions reproduced the model outputs. The local validation suite
passed 37 tests and the independent run validation passed 12/12 checks.

See [`PHASE_B3_REPORT.md`](PHASE_B3_REPORT.md) for cross-state transfer matrices,
runtimes, exact reproducibility, and limitations. Frozen compact outputs are in
[`../../paper_results/local_and_centralized_results/`](../../paper_results/local_and_centralized_results/README.md).
