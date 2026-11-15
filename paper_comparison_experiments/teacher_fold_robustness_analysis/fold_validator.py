#!/usr/bin/env python3
"""Validate the fold assignment and cross-fitting artifacts of one B3.6 run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

try:
    from taxsyn_fl.folds import balanced_audit_folds
except ModuleNotFoundError:  # permit direct execution from outside ``fl``
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from taxsyn_fl.folds import balanced_audit_folds


CHECK_NAMES = (
    "audited_rows_complete",
    "unaudited_have_no_fold",
    "no_row_in_multiple_folds_or_missing",
    "research_channel_excluded",
    "balanced_logic_recomputed",
    "positives_distribution",
    "teacher_never_trains_on_its_fold",
    "oof_only_from_excluding_teacher",
    "membership_changes_across_seeds",
    "seed_separation_recorded",
)
STATES = ("CA", "FL", "IL", "NY", "TX")
TRAINING_SEED = 20260819
KEY = ["tax_unit_id", "tax_year"]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _inside(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _load_tables(tables: Any) -> pd.DataFrame | None:
    if tables is None:
        return None
    if isinstance(tables, pd.DataFrame):
        return tables.copy()
    if isinstance(tables, dict):
        frames = [value for value in tables.values() if isinstance(value, pd.DataFrame)]
        if len(frames) == 1:
            return frames[0].copy()
        raise TypeError("tables mapping must contain exactly one DataFrame")
    from taxsyn_fl.data import load_panel

    return load_panel(tables)


def _config_value(config: dict, flat: str, section: str, nested: str, default: Any) -> Any:
    if flat in config:
        return config[flat]
    value = config.get(section, {})
    return value.get(nested, default) if isinstance(value, dict) else default


def _student_seed(manifest: dict) -> tuple[int, str]:
    """Use an explicit student-job seed when present, otherwise manifest config seed."""
    job = manifest.get("student_job")
    if isinstance(job, dict):
        for location, value in (
            ("student_job.seed", job.get("seed")),
            ("student_job.params.seed", job.get("params", {}).get("seed") if isinstance(job.get("params"), dict) else None),
        ):
            if value is not None:
                return int(value), location
    config = manifest.get("config")
    if isinstance(config, dict) and config.get("seed") is not None:
        return int(config["seed"]), "run_manifest.config.seed (student uses pipeline sparams from this seed)"
    raise AssertionError("student seed absent from run_manifest student_job and config")


def _composition(pt: pd.DataFrame, n_folds: int) -> list[dict[str, int]]:
    audited = pt.loc[pt["audited"].astype(bool)]
    result: list[dict[str, int]] = []
    for fold in range(n_folds):
        part = audited.loc[pd.to_numeric(audited["audit_fold"], errors="coerce") == fold]
        item = {
            "fold": fold,
            "audited_rows": int(len(part)),
            "positives": int(pd.to_numeric(part["observed_label"], errors="coerce").fillna(0).sum()),
        }
        for state in STATES:
            state_part = part.loc[part["state"].astype(str) == state]
            item[state] = int(len(state_part))
        for state in STATES:
            state_part = part.loc[part["state"].astype(str) == state]
            item[f"{state}_pos"] = int(
                pd.to_numeric(state_part["observed_label"], errors="coerce").fillna(0).sum()
            )
        result.append(item)
    return result


def validate_folds(
    run_dir: str | Path,
    tables: Any = None,
    expected_audited_rows: int = 2360,
    fold_seed: int | None = None,
    n_folds: int = 5,
    reference_run: str | Path | None = None,
) -> dict[str, Any]:
    """Return a collected, JSON-serializable validation report for one CF-FSD run."""
    run = Path(run_dir)
    checks: list[dict[str, Any]] = []
    try:
        pt = pd.read_parquet(run / "pseudo_targets.parquet")
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        return {
            "passed": False,
            "checks": [{"name": name, "passed": False, "detail": detail} for name in CHECK_NAMES],
            "composition": [],
            "positives_min": 0,
            "positives_max": 0,
        }

    composition = _composition(pt, n_folds)
    positives = [item["positives"] for item in composition]
    audited = pt.loc[pt["audited"].astype(bool)].copy()

    def record(name: str, function: Callable[[], str]) -> None:
        try:
            detail = function()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # every independent audit result must be retained
            checks.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

    def audited_rows_complete() -> str:
        required = {*KEY, "audited", "audit_fold"}
        assert required <= set(pt.columns), f"missing columns {sorted(required - set(pt.columns))}"
        assert len(audited) == expected_audited_rows, (
            f"found {len(audited)} audited rows, expected {expected_audited_rows}"
        )
        fold = pd.to_numeric(audited["audit_fold"], errors="coerce")
        assert fold.notna().all() and fold.between(0, n_folds - 1).all(), "audited fold outside valid range"
        duplicates = int(audited.duplicated(KEY, keep=False).sum())
        assert duplicates == 0, f"{duplicates} audited rows have duplicate keys"
        return f"{len(audited)} unique audited keys, each assigned once to folds 0..{n_folds - 1}"

    def unaudited_have_no_fold() -> str:
        unaudited = pt.loc[~pt["audited"].astype(bool)]
        values = pd.to_numeric(unaudited["audit_fold"], errors="coerce")
        bad = int((values != -1).sum())
        assert bad == 0, f"{bad} unaudited rows do not use sentinel -1"
        return f"{len(unaudited)} unaudited rows all use pipeline sentinel -1"

    def no_row_in_multiple_folds_or_missing() -> str:
        fold_sets: list[set[tuple[Any, Any]]] = []
        for fold in range(n_folds):
            rows = audited.loc[pd.to_numeric(audited["audit_fold"], errors="coerce") == fold, KEY]
            keys = [tuple(value) for value in rows.itertuples(index=False, name=None)]
            assert len(keys) == len(set(keys)), f"duplicate key within fold {fold}"
            fold_sets.append(set(keys))
        for left in range(n_folds):
            for right in range(left + 1, n_folds):
                assert fold_sets[left].isdisjoint(fold_sets[right]), f"folds {left} and {right} overlap"
        union = set().union(*fold_sets)
        audited_keys = set(audited[KEY].itertuples(index=False, name=None))
        assert union == audited_keys, "fold union differs from audited key set"
        assert len(union) == expected_audited_rows, (
            f"fold union has {len(union)} keys, expected {expected_audited_rows}; rows are missing or duplicated"
        )
        return f"{n_folds} disjoint fold sets union to all {len(union)} expected audited keys"

    def research_channel_excluded() -> str:
        source = _load_tables(tables)
        if source is not None:
            research = pd.Series(False, index=source.index)
            evidence_columns: list[str] = []
            if "selection_channel" in source.columns:
                research |= source["selection_channel"].fillna("").astype(str).str.lower().str.contains("research|random")
                evidence_columns.append("selection_channel")
            for column in source.columns:
                lowered = str(column).lower()
                if column == "selection_channel" or not ("research" in lowered or "random" in lowered):
                    continue
                values = source[column]
                if pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
                    research |= pd.to_numeric(values, errors="coerce").fillna(0).astype(bool)
                    evidence_columns.append(str(column))
            if evidence_columns:
                assert set(KEY) <= set(source.columns), "research evidence table lacks row keys"
            else:
                source = None
        if source is not None:
            if "tax_year" in source and pd.to_numeric(source["tax_year"], errors="coerce").notna().any():
                research &= pd.to_numeric(source["tax_year"], errors="coerce").between(2019, 2022)
            research_keys = set(source.loc[research, KEY].itertuples(index=False, name=None))
            audited_keys = set(audited[KEY].itertuples(index=False, name=None))
            overlap = audited_keys & research_keys
            assert not overlap, f"{len(overlap)} research/random rows are marked audited"
            return (
                f"table evidence ({', '.join(evidence_columns)}): 0 of {len(research_keys)} "
                "research/random training rows are audited"
            )
        contract = _json(run / "data_contract.json")
        count = contract.get("operational_audits_train")
        assert count is not None, "no research-channel table evidence or operational audit count in contract"
        assert int(count) == len(audited), f"contract operational count {count} != artifact audited count {len(audited)}"
        return (
            "contract evidence only (artifacts expose operational audits, no research flag): "
            f"audited rows equal operational_audits_train={int(count)}"
        )

    def balanced_logic_recomputed() -> str:
        assert fold_seed is not None, "fold_seed is required for independent recomputation"
        labels = pd.to_numeric(audited["observed_label"], errors="raise")
        assert labels.notna().all(), "audited observed labels contain nulls"
        source = pd.DataFrame({
            "client_id": audited["client_id"].to_numpy(),
            "observed_positive_gap": labels.astype(int).to_numpy(),
        })
        expected = balanced_audit_folds(
            source, "client_id", "observed_positive_gap", n_folds=n_folds, seed=int(fold_seed)
        )
        stored = pd.to_numeric(audited["audit_fold"], errors="raise").astype(int).to_numpy()
        assert np.array_equal(expected, stored), f"{int(np.sum(expected != stored))} stored folds differ from recomputation"
        for client, group in audited.groupby("client_id", observed=True):
            row_counts = group["audit_fold"].astype(int).value_counts().reindex(range(n_folds), fill_value=0)
            pos_counts = group.loc[labels.loc[group.index].astype(int) == 1, "audit_fold"].astype(int).value_counts().reindex(range(n_folds), fill_value=0)
            assert int(row_counts.max() - row_counts.min()) <= 1, f"client {client} row counts differ by >1"
            assert int(pos_counts.max() - pos_counts.min()) <= 1, f"client {client} positive counts differ by >1"
        return (
            f"exact seed-{fold_seed} assignment reproduced in stored order; per-client total-row and "
            "positive fold counts each differ by at most 1"
        )

    def positives_distribution() -> str:
        total = int(pd.to_numeric(audited["observed_label"], errors="coerce").fillna(0).sum())
        assert total == sum(positives), f"total positives {total} != fold sum {sum(positives)}"
        zeros = [fold for fold, count in enumerate(positives) if count == 0]
        note = f"; informational zero-positive folds={zeros}" if zeros else ""
        return f"per-fold positives={positives}, min={min(positives)}, max={max(positives)}, total={total}{note}"

    def teacher_never_trains_on_its_fold() -> str:
        teachers = _json(run / "teachers.json")
        assert isinstance(teachers, list) and len(teachers) == n_folds, f"expected {n_folds} teacher records"
        by_fold = {int(item["fold"]): item for item in teachers}
        assert set(by_fold) == set(range(n_folds)), "teacher fold records are not exactly 0..K-1"
        for fold, item in by_fold.items():
            held = int((audited["audit_fold"].astype(int) == fold).sum())
            assert int(item["held_out_fold_excluded"]) == fold, f"teacher {fold} exclusion marker wrong"
            assert int(item["held_out_audited_rows"]) == held, f"teacher {fold} held-out count wrong"
            assert int(item["training_audited_rows"]) == len(audited) - held, f"teacher {fold} training count wrong"
            clients = item.get("clients")
            assert isinstance(clients, dict), f"teacher {fold} clients record missing"
            expected_training = audited.loc[audited["audit_fold"].astype(int) != fold]
            expected_clients = {}
            for client, group in expected_training.groupby("client_id", observed=True):
                positive_count = int(group["observed_label"].sum())
                expected_clients[str(client)] = {
                    "rows": int(len(group)),
                    "positives": positive_count,
                    "negatives": int(len(group) - positive_count),
                }
            recorded_clients = {
                str(client): {
                    key: int(value[key])
                    for key in ("rows", "positives", "negatives")
                }
                for client, value in clients.items()
            }
            assert recorded_clients == expected_clients, (
                f"teacher {fold} recorded client training aggregates are not exactly the non-{fold} folds"
            )
            for value in clients.values():
                if isinstance(value, dict) and "audit_fold" in value:
                    assert int(value["audit_fold"]) != fold, f"teacher {fold} client training record includes held fold"
        return "all teacher markers/counts and per-client training aggregates exactly match rows outside that teacher's fold"

    def oof_only_from_excluding_teacher() -> str:
        scores = pd.read_parquet(run / "teacher_scores.parquet")
        required = {*KEY, "base_score", *(f"teacher_fold{fold}" for fold in range(n_folds))}
        assert required <= set(scores.columns), f"teacher scores missing {sorted(required - set(scores.columns))}"
        assert not scores.duplicated(KEY).any(), "teacher_scores has duplicate keys"
        assert not pt.duplicated(KEY).any(), "pseudo_targets has duplicate keys; cannot align teacher scores"
        aligned = pt.merge(scores, on=KEY, how="left", validate="one_to_one", suffixes=("", "_scores"))
        assert len(aligned) == len(pt) and aligned["base_score_scores"].notna().all(), "teacher scores do not cover pseudo targets"
        matrix = aligned[[f"teacher_fold{fold}" for fold in range(n_folds)]].to_numpy(float)
        base = aligned["base_score"].to_numpy(float)
        audit_mask = aligned["audited"].astype(bool).to_numpy()
        folds = aligned["audit_fold"].astype(int).to_numpy()
        expected_base = matrix.mean(axis=1)
        teacher_mean = expected_base.copy()
        audited_positions = np.flatnonzero(audit_mask)
        expected_base[audited_positions] = matrix[audited_positions, folds[audited_positions]]
        assert np.allclose(base, aligned["base_score_scores"].to_numpy(float), rtol=0, atol=1e-6), "base_score differs between artifacts"
        assert np.allclose(base, expected_base, rtol=0, atol=1e-6), "base_score is not OOF-for-audited/mean-for-unaudited"
        for fold in range(n_folds):
            positions = np.flatnonzero(audit_mask & (folds == fold))
            if len(positions):
                assert not np.allclose(base[positions], teacher_mean[positions], rtol=0, atol=1e-6), (
                    f"fold {fold} audited base scores are indistinguishable from teacher means"
                )
        config = _json(run / "run_config.json")
        alpha = float(_config_value(config, "alpha", "pseudo", "alpha", 0.05))
        clip_q = float(_config_value(config, "pseudo_clip_quantile", "pseudo", "clip_q", 0.975))
        normalize = bool(_config_value(config, "pseudo_normalize", "pseudo", "normalize", False))
        expected_pseudo = np.clip(base.copy(), 0, 1)
        if audit_mask.any():
            propensity = aligned.loc[audit_mask, "propensity"].to_numpy(float)
            weights = 1.0 / np.clip(propensity, 1e-6, 1.0)
            cap = np.quantile(weights[np.isfinite(weights)], clip_q)
            weights = np.minimum(weights, cap)
            if normalize:
                weights = weights / max(weights.mean(), 1e-12)
            labels = aligned.loc[audit_mask, "observed_label"].to_numpy(float)
            expected_pseudo[audit_mask] = np.clip(
                base[audit_mask] + alpha * weights * (labels - base[audit_mask]), 0, 1
            )
        actual = aligned["pseudo_target"].to_numpy(float)
        assert np.allclose(actual, expected_pseudo, rtol=0, atol=1e-6), (
            f"pseudo-target formula differs (max abs error {float(np.nanmax(np.abs(actual - expected_pseudo))):.3g})"
        )
        return "audited base=matching excluded teacher, unaudited base=teacher mean, pseudo formula matches within 1e-6"

    def membership_changes_across_seeds() -> str:
        if reference_run is None:
            return "informational: no reference run supplied"
        reference_path = Path(reference_run)
        reference = pd.read_parquet(reference_path / "pseudo_targets.parquet")
        left = audited[KEY + ["audit_fold"]].rename(columns={"audit_fold": "current_fold"})
        right = reference.loc[reference["audited"].astype(bool), KEY + ["audit_fold"]].rename(columns={"audit_fold": "reference_fold"})
        assert not left.duplicated(KEY).any() and not right.duplicated(KEY).any(), "duplicate audited keys prevent membership comparison"
        joined = left.merge(right, on=KEY, how="outer", validate="one_to_one", indicator=True)
        assert (joined["_merge"] == "both").all(), "reference and current audited key sets differ"
        changed = joined["current_fold"].astype(int) != joined["reference_fold"].astype(int)
        fraction = float(changed.mean()) if len(joined) else 0.0
        ref_seed = _json(reference_path / "run_config.json").get("fold_seed")
        if ref_seed is None:
            for filename in ("fold_assignment.json", "fold_record.json"):
                path = reference_path / filename
                if path.exists():
                    ref_seed = _json(path).get("fold_seed")
                    break
        if ref_seed is None:
            ref_seed = _json(reference_path / "run_config.json").get("seed")
        if fold_seed is not None and ref_seed is not None and int(ref_seed) != int(fold_seed):
            assert fraction > 0, "different fold seeds produced no membership changes"
            return f"different seeds ({ref_seed} vs {fold_seed}); changed fraction={fraction:.6f}"
        return f"informational: same or unrecorded reference fold seed; changed fraction={fraction:.6f}"

    def seed_separation_recorded() -> str:
        config = _json(run / "run_config.json")
        assert int(config["seed"]) == TRAINING_SEED, f"run_config seed is {config.get('seed')!r}"
        teachers = _json(run / "teachers.json")
        for item in teachers:
            fold = item.get("fold")
            assert int(item["seed"]) == TRAINING_SEED, f"teacher {fold} seed is {item.get('seed')!r}"
            assert int(item["params"]["seed"]) == TRAINING_SEED, f"teacher {fold} params.seed is {item.get('params', {}).get('seed')!r}"
        manifest = _json(run / "run_manifest.json")
        student_seed, evidence = _student_seed(manifest)
        assert student_seed == TRAINING_SEED, f"student seed is {student_seed}"
        fold_records = []
        for filename in ("fold_assignment.json", "fold_record.json"):
            path = run / filename
            if path.exists():
                value = _json(path).get("fold_seed")
                assert value is not None, f"{filename} has no fold_seed"
                assert fold_seed is not None and int(value) == int(fold_seed), f"{filename} fold_seed {value} != {fold_seed}"
                fold_records.append(filename)
        fold_note = f"; checked {', '.join(fold_records)}" if fold_records else "; fold record absent (skipped with note)"
        return f"training/teacher/student seed fixed at {TRAINING_SEED}; student evidence={evidence}{fold_note}"

    functions = (
        audited_rows_complete,
        unaudited_have_no_fold,
        no_row_in_multiple_folds_or_missing,
        research_channel_excluded,
        balanced_logic_recomputed,
        positives_distribution,
        teacher_never_trains_on_its_fold,
        oof_only_from_excluding_teacher,
        membership_changes_across_seeds,
        seed_separation_recorded,
    )
    for name, function in zip(CHECK_NAMES, functions):
        record(name, function)
    return {
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "composition": composition,
        "positives_min": min(positives),
        "positives_max": max(positives),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--fold-seed", required=True, type=int)
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if _inside(args.out, args.run_dir):
        parser.error("refusing --out inside run-dir")
    report = validate_folds(
        args.run_dir, fold_seed=args.fold_seed, reference_run=args.reference_run
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for check in report["checks"]:
        print(f"{'PASS' if check['passed'] else 'FAIL'} {check['name']}: {check['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
