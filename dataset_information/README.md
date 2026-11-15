# Dataset Information

This directory documents the frozen synthetic TaxSyn release used by every model
and comparison in the repository. The data itself is not committed here.

## Dataset at a glance

| Item | Value |
| --- | --- |
| Tax units | 100,000 |
| Unit-year rows | 700,000 |
| Years | 2019-2025 |
| State clients | CA, FL, IL, NY, TX |
| Model features | 141 |
| Train / validation / test | 2019-2022 / 2023 / 2024-2025 |
| Operational audited training rows | 2,360 |
| Observed positive audited rows | 47 |

The client is the state. A tax unit remains associated with its state, and the
time split prevents future years from entering training.

## Label boundary

The release contains two conceptually different label channels:

- **Observed audit labels** represent what the learning system is allowed to see.
  They are selectively observed and provide the 2,360-row operational training set.
- **Latent labels** represent complete synthetic ground truth. They are available
  only to the evaluator for metrics on the validation and test years.

No latent outcome, future audit result, or target-derived history is allowed into
the feature matrix. This boundary is central to the student-teacher experiment:
the method asks whether the unlabeled population can contribute through teacher
scores without pretending that hidden outcomes are known.

## Files in this directory

| File | Purpose |
| --- | --- |
| [`release_card.md`](release_card.md) | Human-readable release identity, scope, and limitations |
| [`methodology.md`](methodology.md) | How the synthetic panel, audits, labels, and split were constructed |
| [`data_dictionary.md`](data_dictionary.md) | Definitions and types for release fields |
| [`manifest.json`](manifest.json) | Compact machine-readable file inventory and hashes |
| [`dataset-release.v1.json`](dataset-release.v1.json) | Versioned release contract consumed by validation tooling |

## Expected extracted layout

The model configuration expects `TAXSYN_TABLES` to point at a directory containing
the release tables, including the feature panel and the observed and latent label
tables. The canonical files are:

```text
tables/
|-- flat_features.parquet
|-- labels_observed.parquet
`-- labels_latent.parquet
```

Before training, the loaders verify the release identity and the expected split,
feature, row, and key contracts. See the primary model's data and manifest modules
for the executable checks.

## What this dataset can and cannot support

It supports controlled comparisons of selective-label learning, client
fragmentation, and federated training because full synthetic truth is available to
the evaluator. It does not establish performance, fairness, calibration, privacy,
or operational value on real taxpayer data.
