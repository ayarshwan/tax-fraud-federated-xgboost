# Core data dictionary

| Table | Grain | Purpose |
|---|---|---|
| `persons` | person | Stable synthetic identity and baseline attributes |
| `tax_units` | filing unit | Stable return unit and filer relationships |
| `person_years` | person-year | Residence, age, role and panel observation state |
| `tax_unit_years` | tax-unit-year | Filing status and unit-level longitudinal state |
| `economic_events` | event | Explicit migration, employment, family and business transitions |
| `economic_truth` | tax-unit-year | Latent true income and deductible activity |
| `information_documents` | document | Third-party reports with visibility |
| `returns_true` | tax-unit-year | Legally correct result under the configured engine |
| `returns_reported` | tax-unit-year | Filed or nonfiled taxpayer representation |
| `payments` | tax-unit-year | Withholding and remittances |
| `audits` | tax-unit-year | Selection, detection and examination result |
| `labels_latent` | tax-unit-year | Uncensored simulator truth and tax-gap components |
| `labels_observed` | tax-unit-year | Censored audit-observed labels and sampling probabilities |
| `labels` | tax-unit-year | Combined latent truth, audit outcomes and split tags |
| `calibration_weights` | tax-unit-year | Population and benchmark weights |
| `calibration_diagnostics` | tax-year-target | Target and achieved values with absolute percentage error |
| `flat_features` | tax-unit-year | Leakage-controlled model-time features |
| `benchmark_features` | sampled tax-unit-year | Case-enriched leakage-controlled model-time features |
| `benchmark_labels` | sampled tax-unit-year | Case-enriched labels with benchmark sampling weights |
| `external_fidelity_cells` | metric-year-state-income-band | External target comparisons and cell-level errors |
| `external_fidelity_summary` | metric | Aggregate external target comparisons and weighted error |

Amounts use `true_`, `reported_`, `audit_adjusted_`, or `observed_` prefixes. Absence of a document row
means the document is structurally inapplicable. Nullable values require a companion semantic status;
the initial pipeline otherwise emits complete fields.

## Release directory layout

A release is written under `<run.output_dir>/tables/<table>.parquet`, one file per table. The
directory naming convention `shard=000` (e.g. `taxsyn_release_v21/shard=000/`) is a **reserved,
forward-compatible single-shard layout, not an implemented sharding feature**: the current generator
always produces exactly one shard per release, named `shard=000`. Real multi-shard generation
(splitting one release's tables across `shard=000`, `shard=001`, ... — shard count/size semantics,
row- vs. tax-unit-based partitioning, cross-shard consistency, hashes, parallel/distributed
generation) is explicitly out of scope for this layout convention and has not been designed. Do not
assume additional shards exist or can be requested; `RunConfig.batch_size` is similarly reserved and
not wired to any batching/sharding behavior today (see its docstring in `src/taxsyn/config.py`).
