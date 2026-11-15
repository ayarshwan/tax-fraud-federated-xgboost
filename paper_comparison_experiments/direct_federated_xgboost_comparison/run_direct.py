#!/usr/bin/env python3
"""Run the Phase B2 Direct federated-XGBoost experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from direct_b2 import run_direct_b2
from direct_config import load_direct_config
from taxsyn_fl.federated_xgb import federated_capability_available


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    config = load_direct_config(args.config)
    if not federated_capability_available():
        parser.exit(
            2,
            "Direct Phase B2 requires an XGBoost build with "
            "build_info()['USE_FEDERATED'] == True.\n",
        )
    metrics = run_direct_b2(config, args.out)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
