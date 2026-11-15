#!/usr/bin/env python3
"""Render the private Kaggle kernel for Phase B3 local/central training."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path


VALID_STAGES = ("env", "tests", "data", "contract", "full")


def render_script(source: str, run_tag: str, stages: list[str]) -> str:
    replacements = {
        "RUN_TAG": repr(run_tag),
        "STAGES": repr(stages),
        "XGBOOST_PIN": repr("xgboost==3.1.2"),
    }
    rendered = source
    for name, value in replacements.items():
        rendered, count = re.subn(
            rf"(?m)^{name}\s*=.*$", f"{name} = {value}", rendered, count=1
        )
        if count != 1:
            raise ValueError(f"could not uniquely replace {name}")
    ast.parse(rendered)
    return rendered


def kernel_metadata(user: str) -> dict:
    return {
        "id": f"{user}/local-central-phase-b3-run",
        "title": "local-central-phase-b3-run",
        "code_file": "run_phase_b3.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [
            f"{user}/tax-fraud-local-central-phase-b3-code",
            f"{user}/tax-fraud-v21-phase-b1-data",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }


def build_kernel(user: str, tag: str, out: Path, stages: list[str]) -> None:
    unknown = [stage for stage in stages if stage not in VALID_STAGES]
    ordered = [stage for stage in VALID_STAGES if stage in stages]
    if unknown or not stages or stages != ordered:
        raise ValueError(
            f"stages must be a non-empty ordered subset of {VALID_STAGES}: {stages}"
        )
    source = Path(__file__).with_name("run_phase_b3.py").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_phase_b3.py").write_text(
        render_script(source, tag, stages), encoding="utf-8"
    )
    (out / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata(user), indent=2), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stages", default=",".join(VALID_STAGES))
    args = parser.parse_args(argv)
    stages = [item.strip() for item in args.stages.split(",") if item.strip()]
    build_kernel(args.user, args.tag, args.out, stages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
