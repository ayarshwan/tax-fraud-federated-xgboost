# Research Documentation

This directory preserves the reasoning and audit trail behind the paper results.
It is not another model implementation. Use it to trace what was run, what changed,
which checks passed, and how conclusions were revised as new comparisons were added.

## Contents

| Path | Purpose |
| --- | --- |
| [`analysis/`](analysis/README.md) | Phase ledger, experiment sections, independent audits, and tracker tests |

The authoritative numerical summaries intended for readers are under
[`../paper_results/`](../paper_results/README.md). The files here provide the more
detailed provenance behind those summaries.

## How to read the evidence

1. Start with the repository README for the model and experiment map.
2. Read the relevant experiment README under `paper_comparison_experiments/`.
3. Inspect the frozen result README and CSV/JSON evidence under `paper_results/`.
4. Use `analysis/TRACK_B_EXPERIMENT_LOG.md` when a run-level decision, correction,
   failure, or provenance question needs to be audited.

The tracker distinguishes completed evidence from planned or unfinished work. A
historical value is not treated as a paper result unless its data contract,
configuration, validation, and provenance were frozen.
