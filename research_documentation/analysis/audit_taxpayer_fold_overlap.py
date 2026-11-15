"""Read-only audit: do audited rows of one taxpayer (tax_unit_id) fall in different CF-FSD folds?

Reads only existing pseudo_targets.parquet files (frozen B1 run and the five B3.6 runs); writes one JSON
to --out (default next to this script). Nothing is retrained and no run directory is modified.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B1 = ROOT / "kaggle_out" / "run1_full" / "b1_run1" / "run"
B36 = ROOT / "phase_b36_outputs"
SEEDS = (20260819, 20260820, 20260821, 20260822, 20260823)


def audit_run(run: Path) -> dict:
    pt = pd.read_parquet(run / "pseudo_targets.parquet",
                         columns=["tax_unit_id", "tax_year", "state", "client_id", "audited", "audit_fold", "observed_label"])
    a = pt[pt["audited"].astype(bool)]
    rows = len(a)
    per = a.groupby("tax_unit_id").size()
    folds = a.groupby("tax_unit_id")["audit_fold"].nunique()
    multi = per[per > 1].index
    span = folds[folds > 1]
    affected = a[a["tax_unit_id"].isin(span.index)]
    clients = a.groupby("tax_unit_id")["client_id"].nunique()
    pos_tp = a.groupby("tax_unit_id")["observed_label"].sum()
    return {
        "audited_rows": int(rows),
        "unique_taxpayers": int(per.size),
        "taxpayers_1_row": int((per == 1).sum()),
        "taxpayers_gt1_rows": int((per > 1).sum()),
        "rows_per_taxpayer_distribution": {int(k): int(v) for k, v in sorted(Counter(per).items())},
        "max_rows_per_taxpayer": int(per.max()),
        "rows_belonging_to_multi_row_taxpayers": int(per[per > 1].sum()),
        "taxpayers_spanning_multiple_folds": int(span.size),
        "affected_audited_rows": int(len(affected)),
        "affected_pct_of_audited_rows": round(100 * len(affected) / rows, 4),
        "folds_spanned_distribution": {int(k): int(v) for k, v in sorted(Counter(span).items())},
        "multi_row_taxpayers_all_in_one_fold": int(len(multi) - span.size),
        "taxpayers_with_rows_in_more_than_one_client": int((clients > 1).sum()),
        "taxpayers_with_gt1_positive_rows": int((pos_tp > 1).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("taxpayer_fold_overlap.json"))
    a = ap.parse_args()
    result = {"frozen_b1_run1": audit_run(B1)}
    for s in SEEDS:
        result[f"b36_fold_seed_{s}"] = audit_run(B36 / f"fold_seed_{s}")
    a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    keys = ["unique_taxpayers", "taxpayers_1_row", "taxpayers_gt1_rows", "max_rows_per_taxpayer",
            "taxpayers_spanning_multiple_folds", "affected_audited_rows", "affected_pct_of_audited_rows",
            "folds_spanned_distribution", "taxpayers_with_rows_in_more_than_one_client"]
    for name, r in result.items():
        print(name, {k: r[k] for k in keys})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
