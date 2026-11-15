# Frozen Paper Results

This directory contains compact, committed evidence from the completed paper
experiments. It is the place to read the reported numbers without rerunning
federated training.

## Result index

| Folder | Phase | Evidence |
| --- | --- | --- |
| [`main_student_teacher_results/`](main_student_teacher_results/README.md) | B1 | Two validated CF-FSD runs, metrics, configs, contracts, and environments |
| [`direct_federated_results/`](direct_federated_results/README.md) | B2 | Direct versus CF-FSD comparison and reproducibility record |
| [`local_and_centralized_results/`](local_and_centralized_results/README.md) | B3 | Local, Direct, CF-FSD, and Centralized comparison tables |
| [`training_seed_results/`](training_seed_results/README.md) | B3.5 | Five-seed summaries, paired differences, and rank stability |
| [`teacher_fold_results/`](teacher_fold_results/README.md) | B3.6 | Five-fold-seed summaries, fold audit, and variability comparison |

## Reading order

1. Read the README in the relevant result folder.
2. Use the phase report for the complete design and interpretation.
3. Use CSV files for tables and plotting.
4. Use JSON files for exact machine-readable values, status, and audit evidence.
5. Follow the matching directory under
   [`../paper_comparison_experiments/`](../paper_comparison_experiments/README.md)
   for implementation and tests.

## What is not stored here

The repository does not commit full trained models, large prediction parquet files,
complete pseudo-target tables, raw datasets, or temporary Kaggle work directories.
Those artifacts are represented by manifests, hashes, validation reports, and
compact summaries and should be distributed separately as versioned release assets
when public reproduction requires them.

## Evidence boundary

All results use synthetic TaxSyn data. The primary result is AUPRC on latent future-
year truth held behind the evaluator boundary. The numbers demonstrate behavior
under the frozen synthetic protocol; they do not establish real-world tax-fraud
performance, production readiness, privacy, or policy validity.
