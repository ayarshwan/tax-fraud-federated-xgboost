#!/usr/bin/env python3
"""Render the private Kaggle kernel for the Phase B3.5 multi-seed run."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path


VALID_STAGES = ("env", "tests", "data", "contract", "smoke", "seeds")
PREDECLARED_SEEDS = (20260819, 20260820, 20260821, 20260822, 20260823)


def render_script(
    source: str, run_tag: str, stages: list[str], seeds: list[int]
) -> str:
    replacements = {
        "RUN_TAG": repr(run_tag),
        "STAGES": repr(stages),
        "SEEDS": repr(seeds),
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
        "id": f"{user}/multiseed-phase-b35-run",
        "title": "multiseed-phase-b35-run",
        "code_file": "run_phase_b35.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [
            f"{user}/tax-fraud-multiseed-phase-b35-code",
            f"{user}/tax-fraud-v21-phase-b1-data",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }


def _validate_stages(stages: list[str]) -> None:
    unknown = [stage for stage in stages if stage not in VALID_STAGES]
    ordered = [stage for stage in VALID_STAGES if stage in stages]
    if unknown or not stages or stages != ordered or "seeds" not in stages:
        raise ValueError(
            f"stages must be an ordered subset of {VALID_STAGES} and include seeds: "
            f"{stages}"
        )


def _validate_seeds(seeds: list[int]) -> None:
    ordered = [seed for seed in PREDECLARED_SEEDS if seed in seeds]
    if not seeds or len(seeds) != len(set(seeds)) or seeds != ordered:
        raise ValueError(
            "seeds must be an ordered, non-empty subset of "
            f"{PREDECLARED_SEEDS}: {seeds}"
        )


def build_kernel(
    user: str, tag: str, out: Path, stages: list[str], seeds: list[int]
) -> None:
    _validate_stages(stages)
    _validate_seeds(seeds)
    source = Path(__file__).with_name("run_phase_b35.py").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_phase_b35.py").write_text(
        render_script(source, tag, stages, seeds), encoding="utf-8"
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
        "--seeds", default=",".join(str(seed) for seed in PREDECLARED_SEEDS)
    )
    args = parser.parse_args(argv)
    stages = [item.strip() for item in args.stages.split(",") if item.strip()]
    try:
        seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    except ValueError as exc:
        parser.error(f"--seeds must be comma-separated integers: {exc}")
    build_kernel(args.user, args.tag, args.out, stages, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
