#!/usr/bin/env python3
"""Render the private Kaggle kernel for the Phase B3.6 fold-seed run."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path


VALID_STAGES = ("env", "tests", "data", "contract", "smoke", "folds")
PREDECLARED_FOLD_SEEDS = (20260819, 20260820, 20260821, 20260822, 20260823)


def render_script(
    source: str, run_tag: str, stages: list[str], fold_seeds: list[int]
) -> str:
    replacements = {
        "RUN_TAG": repr(run_tag),
        "STAGES": repr(stages),
        "FOLD_SEEDS": repr(fold_seeds),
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
        "id": f"{user}/foldseed-phase-b36-run",
        "title": "foldseed-phase-b36-run",
        "code_file": "run_phase_b36.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [
            f"{user}/tax-fraud-foldseed-phase-b36-code",
            f"{user}/tax-fraud-v21-phase-b1-data",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }


def _validate_stages(stages: list[str]) -> None:
    unknown = [stage for stage in stages if stage not in VALID_STAGES]
    ordered = [stage for stage in VALID_STAGES if stage in stages]
    if unknown or not stages or stages != ordered or "folds" not in stages:
        raise ValueError(
            f"stages must be an ordered subset of {VALID_STAGES} and include folds: "
            f"{stages}"
        )


def _validate_fold_seeds(fold_seeds: list[int]) -> None:
    ordered = [seed for seed in PREDECLARED_FOLD_SEEDS if seed in fold_seeds]
    if (
        not fold_seeds
        or len(fold_seeds) != len(set(fold_seeds))
        or fold_seeds != ordered
    ):
        raise ValueError(
            "fold seeds must be an ordered, non-empty subset of "
            f"{PREDECLARED_FOLD_SEEDS}: {fold_seeds}"
        )


def build_kernel(
    user: str, tag: str, out: Path, stages: list[str], fold_seeds: list[int]
) -> None:
    _validate_stages(stages)
    _validate_fold_seeds(fold_seeds)
    source = Path(__file__).with_name("run_phase_b36.py").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_phase_b36.py").write_text(
        render_script(source, tag, stages, fold_seeds), encoding="utf-8"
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
    parser.add_argument(
        "--seeds", default=",".join(str(seed) for seed in PREDECLARED_FOLD_SEEDS)
    )
    args = parser.parse_args(argv)
    stages = [item.strip() for item in args.stages.split(",") if item.strip()]
    try:
        fold_seeds = [
            int(item.strip()) for item in args.seeds.split(",") if item.strip()
        ]
    except ValueError as exc:
        parser.error(f"--seeds must be comma-separated integers: {exc}")
    build_kernel(args.user, args.tag, args.out, stages, fold_seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
