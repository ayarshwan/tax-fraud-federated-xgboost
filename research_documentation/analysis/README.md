# Analysis and Experiment Ledger

This folder is the detailed research notebook for phases B1 through B3.6. It keeps
the long-form experiment record, focused phase write-ups, automated integrity
checks, and independent audits that support the compact paper results.

## Main files

| File or directory | What it records |
| --- | --- |
| [`TRACK_B_EXPERIMENT_LOG.md`](TRACK_B_EXPERIMENT_LOG.md) | Chronological source of record for configurations, runs, checks, results, decisions, and limitations |
| [`b3_section.md`](b3_section.md) | Local and centralized comparison section |
| [`b35_section.md`](b35_section.md) | Training-seed robustness section |
| [`b36_section.md`](b36_section.md) | Audit-fold robustness section |
| [`tracker_sources.json`](tracker_sources.json) | Machine-readable sources used by the tracker |
| [`tracker_tool.py`](tracker_tool.py) | Tracker generation and consistency helper |
| [`check_tracker_integrity.py`](check_tracker_integrity.py) | Checks references and required experiment fields |
| [`audit_taxpayer_fold_overlap.py`](audit_taxpayer_fold_overlap.py) | Verifies taxpayer separation across cross-fit folds |
| [`CF_FSD_TAXPAYER_FOLD_AUDIT.md`](CF_FSD_TAXPAYER_FOLD_AUDIT.md) | Human-readable fold-overlap audit conclusion |
| `b36_codex/` | Preserved task and review transcripts for the fold-sensitivity implementation |
| `tests/` | Automated checks for tracker and B3.6 documentation integrity |

## What the tracker protects against

The ledger makes it possible to distinguish:

- a completed run from a planned experiment;
- a frozen configuration from a later idea;
- evaluator-only latent truth from operational training labels;
- test-set bootstrap uncertainty from training-seed variability;
- training-seed sensitivity from audit-fold sensitivity;
- an exact rerun from a numerically equivalent federated rerun;
- a supported conclusion from a limitation or negative result.

Run the tracker checks from this directory with:

```bash
python -m pytest -q tests
python check_tracker_integrity.py
```

The tracker is intentionally detailed. For a concise interpretation of the final
numbers, use [`../../paper_results/`](../../paper_results/README.md).
