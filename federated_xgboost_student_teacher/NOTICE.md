# Notice

This package is a research extension, not a production tax-administration system. It studies
horizontal cross-silo federated learning on the TaxSyn V2 longitudinal panel under a **selective,
audit-driven label process**: institutional clients have abundant decision-time covariates but
observe true tax-gap labels only through a sparse, biased audit mechanism, and some clients see
zero positive audits.

The 25-office topology (`office25_hash`, `office25_income`) is a **controlled deterministic
pseudo-client partition**, not a claim about real IRS office geography. TaxSyn's retained release
carries a `state` column but no real county/office identifier.

Latent TaxSyn labels (`latent_positive_gap`, `true_tax_gap_amount`, and other `labels_latent`
fields) are **evaluator-only**. They must never be moved into operational model inputs, federated
client training, or hyperparameter/model selection. `src/taxsyn_fl/features.py` enforces a
predictor-contract check (`validate_predictors`) that rejects latent/audit-outcome fields and the
`tax_unit_id` identifier from any feature list built through `add_causal_history`.

`upstream/initial_fl_gates/` preserves the original first-generation FL gate scripts and JSON
results verbatim, for research provenance. They are retained specifically to document what was
tried and rejected (see `docs/EXPERIMENTS.md`); they are not the current implementation.

See `docs/NOVELTY_BOUNDARY.md` before writing novelty language, and `docs/SECURITY.md` before
making a privacy/security claim about the federated communicator used here.
