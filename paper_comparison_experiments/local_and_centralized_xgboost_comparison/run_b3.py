"""Command-line entry point for Phase B3 local and centralized references."""

from __future__ import annotations

import argparse
import json

from b3_config import load_b3_config
from local_central_b3 import run_b3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    metrics = run_b3(load_b3_config(args.config), args.out)
    print(
        json.dumps(
            {
                "own_state_auprc": {
                    state: row["auprc"]
                    for state, row in metrics["local"]["own_state"].items()
                },
                "centralized_auprc": metrics["centralized"]["test_latent"]["auprc"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
