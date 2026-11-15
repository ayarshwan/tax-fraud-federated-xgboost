#!/usr/bin/env python3
"""Read-only integrity checks for the living Track B experiment tracker."""
from __future__ import annotations

import argparse
import ast
import csv
import contextlib
import importlib.util
import io
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED_BLOCKS = {
    "overview",
    "crossphase",
    "b1_overall",
    "b1_states",
    "b2_overall",
    "b2_states",
    "b3_results",
    "b35_multiseed",
}
MARKER_RE = re.compile(r"^[ \t]*<!--\s*(/?)AUTO:([A-Za-z0-9_.-]+)\s*-->[ \t]*\r?$", re.MULTILINE)
APPROVED_EDITS = [
    {
        "template_prefix": "- Phases B1 and B2 are frozen (hash manifests in",
        "log_substring": "maintenance rule edit",
        "reason": "frozen-phase list extended to B3 and B3.5",
    },
    {
        "template_prefix": "- Kaggle environment as in Shared definitions; 1 federated job (5 workers + tracker, fresh interpreters). Training 35.0 s",
        "log_substring": "55.5 s",
        "reason": "runtime typo corrected to 56.0 s (documented in Corrections log)",
    },
    {
        "template_prefix": "- Per-state AUPRC gains: CA +0.0134",
        "log_substring": "were bootstrap means",
        "reason": "per-state gains replaced by point differences (documented in Corrections log)",
    },
]


def _result(name: str, passed: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _marker_scan(text: str) -> tuple[bool, str, list[tuple[str, int, int]], dict[str, str]]:
    """Validate markers and return ordered spans plus complete block text."""
    stack: tuple[str, int] | None = None
    spans: list[tuple[str, int, int]] = []
    blocks: dict[str, str] = {}
    counts: dict[str, list[int]] = {}
    for match in MARKER_RE.finditer(text):
        closing, name = match.group(1), match.group(2)
        counts.setdefault(name, [0, 0])[1 if closing else 0] += 1
        if not closing:
            if stack is not None:
                return False, f"nested AUTO block {name!r} inside {stack[0]!r}", [], {}
            stack = (name, match.start())
        else:
            if stack is None:
                return False, f"closing marker for {name!r} has no opening marker", [], {}
            if stack[0] != name:
                return False, f"closing marker for {name!r} does not match open block {stack[0]!r}", [], {}
            start = stack[1]
            end = match.end()
            spans.append((name, start, end))
            blocks[name] = text[start:end]
            stack = None
    if stack is not None:
        return False, f"AUTO block {stack[0]!r} has no closing marker", [], {}
    duplicates = sorted(name for name, pair in counts.items() if pair != [1, 1])
    names = set(counts)
    if duplicates:
        return False, f"markers must occur exactly once; invalid counts for {duplicates}", [], {}
    if names != EXPECTED_BLOCKS:
        return False, f"AUTO block names differ: missing={sorted(EXPECTED_BLOCKS - names)}, extra={sorted(names - EXPECTED_BLOCKS)}", [], {}
    return True, "all eight AUTO blocks are balanced, ordered, unique, and non-nested", spans, blocks


def check_auto_markers(tracker: Path) -> dict[str, Any]:
    ok, detail, _spans, _blocks = _marker_scan(_read(tracker))
    return _result("auto_markers_balanced", ok, detail)


def _outside_auto(text: str) -> str:
    """Remove complete AUTO regions, retaining every byte outside them."""
    parts: list[str] = []
    position = 0
    stack: tuple[str, int] | None = None
    for match in MARKER_RE.finditer(text):
        closing, name = match.group(1), match.group(2)
        if not closing and stack is None:
            parts.append(text[position:match.start()])
            stack = (name, match.start())
        elif closing and stack is not None and stack[0] == name:
            position = match.end()
            stack = None
    if stack is None:
        parts.append(text[position:])
    return "".join(parts)


def _outside_lines(text: str) -> list[tuple[int, str]]:
    inside: str | None = None
    answer: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), 1):
        markers = list(MARKER_RE.finditer(line))
        if markers:
            for marker in markers:
                closing, name = marker.group(1), marker.group(2)
                if closing and inside == name:
                    inside = None
                elif not closing and inside is None:
                    inside = name
            continue
        if inside is None and line:
            answer.append((number, line))
    return answer


def _section(lines: list[str], heading: str, stop_prefix: str | None = None) -> list[tuple[int, str]]:
    start = next((i for i, line in enumerate(lines) if line == heading), None)
    if start is None:
        return []
    end = len(lines)
    if stop_prefix:
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(stop_prefix)), len(lines))
    return [(i + 1, lines[i]) for i in range(start, end) if lines[i]]


def _template_required(text: str) -> list[tuple[int, str]]:
    lines = text.splitlines()
    selected: list[tuple[int, str]] = []
    overview = next((i for i, line in enumerate(lines) if line == "## Overview"), len(lines))
    selected.extend((i + 1, lines[i]) for i in range(overview) if lines[i])

    shared = next((i for i, line in enumerate(lines) if line == "## Shared definitions"), None)
    b1 = next((i for i, line in enumerate(lines) if line.startswith("## Phase B1")), None)
    b3 = next((i for i, line in enumerate(lines) if line.startswith("## Phase B3")), None)
    if shared is not None and b1 is not None:
        selected.extend((i + 1, lines[i]) for i in range(shared, b1) if lines[i])
    if b1 is not None and b3 is not None:
        selected.extend((i + 1, lines[i]) for i in range(b1, b3) if lines[i])

    for heading in ("## Corrections log", "## Change log"):
        start = next((i for i, line in enumerate(lines) if line == heading), None)
        if start is None:
            continue
        for i in range(start + 1, len(lines)):
            if lines[i].startswith("## "):
                break
            if lines[i].startswith("|"):
                selected.append((i + 1, lines[i]))
    return selected


def _required_lines(path: Path, template: bool = False) -> list[tuple[int, str]]:
    text = _read(path)
    candidates = _template_required(text) if template else _outside_lines(text)
    return [(number, line) for number, line in candidates if not MARKER_RE.search(line)]


def _subsequence_errors(required: Iterable[tuple[int, str]], actual: list[str], source: Path) -> list[str]:
    cursor = 0
    errors: list[str] = []
    for line_number, wanted in required:
        try:
            cursor = actual.index(wanted, cursor) + 1
        except ValueError:
            reason = "reordered" if wanted in actual else "missing"
            errors.append(f"{reason} line {source.name}:{line_number}: {wanted}")
    return errors


def _template_subsequence_report(
    required: Iterable[tuple[int, str]], actual: list[str], source: Path, log_text: str
) -> tuple[list[str], list[str], list[str]]:
    cursor = 0
    errors: list[str] = []
    approved: list[str] = []
    matched_entries: set[int] = set()
    for line_number, wanted in required:
        try:
            cursor = actual.index(wanted, cursor) + 1
            continue
        except ValueError:
            pass

        if wanted in actual:
            errors.append(f"reordered line {source.name}:{line_number}: {wanted}")
            continue

        approval = next(
            (
                (index, entry)
                for index, entry in enumerate(APPROVED_EDITS)
                if wanted.startswith(entry["template_prefix"]) and entry["log_substring"] in log_text
            ),
            None,
        )
        if approval is None:
            errors.append(f"missing line {source.name}:{line_number}: {wanted}")
            continue
        index, entry = approval
        matched_entries.add(index)
        approved.append(f"approved edit {source.name}:{line_number}: {entry['reason']}")

    unmatched = [
        f"approved edit entry unmatched (informational): {entry['reason']}"
        for index, entry in enumerate(APPROVED_EDITS)
        if index not in matched_entries
    ]
    return errors, approved, unmatched


def check_historical_text(
    tracker: Path,
    template: Path,
    b3_section: Path,
    b35_section: Path,
    b36_section: Path | None = None,
) -> dict[str, Any]:
    tracker_text = _read(tracker)
    actual = [line for line in _outside_auto(tracker_text).splitlines() if line]
    tracker_lines = tracker_text.splitlines()
    log_start = next((index for index, line in enumerate(tracker_lines) if line == "## Corrections log"), None)
    log_text = "\n".join(tracker_lines[log_start:]) if log_start is not None else ""
    errors, approved, unmatched = _template_subsequence_report(
        _required_lines(template, True), actual, template, log_text
    )
    for source in (b3_section, b35_section):
        errors.extend(_subsequence_errors(_required_lines(source), actual, source))
    informational = unmatched
    if b36_section is not None and b36_section.exists():
        errors.extend(_subsequence_errors(_required_lines(b36_section), actual, b36_section))
    else:
        informational.append("b36_section.md absent; Phase B3.6 historical-text check skipped")
    detail = {
        "errors": errors,
        "approved_edits": approved,
        "informational": informational,
    }
    if errors:
        return _result("historical_text_preserved", False, detail)
    detail["summary"] = "required historical lines are present verbatim and in source order, except approved logged edits"
    return _result("historical_text_preserved", True, detail)


def _table_rows_after(text: str, heading: str) -> list[str]:
    lines = text.splitlines()
    try:
        position = lines.index(heading) + 1
    except ValueError:
        return []
    rows: list[str] = []
    begun = False
    for line in lines[position:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            rows.append(line)
            begun = True
        elif begun and line.strip():
            break
    return rows


def check_logs_append_only(tracker: Path, template: Path) -> dict[str, Any]:
    tracker_text, template_text = _read(tracker), _read(template)
    for heading in ("## Corrections log", "## Change log"):
        baseline = _table_rows_after(template_text, heading)
        current = _table_rows_after(tracker_text, heading)
        if len(current) < len(baseline):
            return _result("corrections_log_append_only", False, f"{heading[3:]} has {len(current)} rows; baseline has {len(baseline)}")
        errors = _subsequence_errors(enumerate(baseline, 1), current, template)
        if errors:
            return _result("corrections_log_append_only", False, [f"{heading[3:]}: {error}" for error in errors])
    return _result("corrections_log_append_only", True, "Corrections log and Change log retain all baseline rows and have not shrunk")


def _import_tool(path: Path):
    spec = importlib.util.spec_from_file_location("_tracker_tool_integrity_copy", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_refresh_boundaries(
    tracker: Path, tool_path: Path, sources: Path, source_root: Path
) -> dict[str, Any]:
    original = Path(tracker).read_bytes()
    original_text = original.decode("utf-8")
    ok, detail, _spans, original_blocks = _marker_scan(original_text)
    if not ok:
        return _result("refresh_only_touches_auto_blocks", False, f"cannot simulate refresh: {detail}")
    try:
        with tempfile.TemporaryDirectory(prefix="tracker-integrity-") as tmp:
            copy = Path(tmp) / Path(tracker).name
            copy.write_bytes(original)
            tool = _import_tool(tool_path)
            tool.TRACKER = copy
            tool.SOURCES = Path(sources)
            tool.ROOT = Path(source_root)
            src = tool.load_sources()
            with contextlib.redirect_stdout(io.StringIO()):
                tool.refresh(src)
            first = copy.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                tool.refresh(src)
            second = copy.read_bytes()
        first_text = first.decode("utf-8")
        if _outside_auto(first_text).encode("utf-8") != _outside_auto(original_text).encode("utf-8"):
            return _result("refresh_only_touches_auto_blocks", False, "refresh changed bytes outside AUTO blocks")
        if first != second:
            return _result("refresh_only_touches_auto_blocks", False, "a second refresh changed the tracker")
        refreshed_ok, refreshed_detail, _s, refreshed_blocks = _marker_scan(first_text)
        if not refreshed_ok:
            return _result("refresh_only_touches_auto_blocks", False, f"refreshed copy is malformed: {refreshed_detail}")
        stale = sorted(name for name in EXPECTED_BLOCKS if original_blocks.get(name) != refreshed_blocks.get(name))
        if stale:
            return _result("refresh_only_touches_auto_blocks", False, f"real tracker has stale AUTO blocks: {stale}")
    except Exception as exc:  # report a check result instead of aborting the full audit
        return _result("refresh_only_touches_auto_blocks", False, f"refresh simulation raised {type(exc).__name__}: {exc}")
    return _result("refresh_only_touches_auto_blocks", True, "outside text is unchanged, refresh is idempotent, and real AUTO blocks are current")


def _resolved_sources(sources: Path, source_root: Path) -> dict[str, Path | Any]:
    raw = json.loads(_read(sources))
    return {key: source_root / value if isinstance(value, str) else value for key, value in raw.items()}


def check_numbers(tracker: Path, sources: Path, source_root: Path) -> dict[str, Any]:
    try:
        src = _resolved_sources(sources, source_root)
        b1 = json.loads(_read(Path(src["b1_run1"]) / "metrics.json"))["test_latent"]["auprc"]
        b2 = json.loads(_read(Path(src["b2_run1"]) / "metrics.json"))["test_latent"]["auprc"]
        summary: dict[tuple[str, str], dict[str, str]] = {}
        with Path(src["b35_summary"]).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                summary[(row["model"], row["metric"])] = row
        direct = float(summary[("G_XGB_DIRECT", "auprc")]["mean"])
        cf_fsd = float(summary[("G_XGB_CF_FSD", "auprc")]["mean"])
        ok, detail, _spans, blocks = _marker_scan(_read(tracker))
        if not ok:
            raise ValueError(detail)
        overview = blocks["overview"]
        expected = {
            "B1 overall AUPRC": f"{float(b1):.4f}",
            "B2 overall AUPRC": f"{float(b2):.4f}",
            "B3.5 Direct mean AUPRC": f"{direct:.4f}",
            "B3.5 CF-FSD mean AUPRC": f"{cf_fsd:.4f}",
        }
        notes: list[str] = []
        b36_path = src.get("b36_summary")
        if b36_path and Path(b36_path).exists():
            b36_data = json.loads(_read(Path(b36_path)))
            b36_auprc = next(
                item for item in b36_data["fold_variability_summary"] if item["metric"] == "auprc"
            )
            expected["B3.6 CF-FSD mean AUPRC"] = f"{float(b36_auprc['mean']):.4f}"
            expected["B3.6 CF-FSD std AUPRC"] = f"{float(b36_auprc['std']):.4f}"
        else:
            notes.append("b36_summary absent; Phase B3.6 artifact-number check skipped")
        missing = [f"{label}={value}" for label, value in expected.items() if value not in overview]
        if missing:
            return _result("numbers_match_artifacts", False, "overview is missing " + ", ".join(missing))
    except Exception as exc:
        return _result("numbers_match_artifacts", False, f"artifact verification raised {type(exc).__name__}: {exc}")
    detail: Any = f"overview contains artifact-derived values: {expected}"
    if notes:
        detail = {"summary": detail, "informational": notes}
    return _result("numbers_match_artifacts", True, detail)


def review_tool(tool_path: Path) -> list[dict[str, str]]:
    text = _read(tool_path)
    findings: list[dict[str, str]] = []
    if "if pat.search(text):" in text:
        findings.append({"severity": "warning", "finding": "refresh silently skips a recognized block whose markers are missing; it does not require all BLOCKS to be replaced."})
    if "-->.*?<!-- /AUTO:" in text and "re.S" in text:
        findings.append({"severity": "warning", "finding": "refresh uses independent non-greedy DOTALL regex replacements, so malformed or crossed marker structure is not rejected before writing."})
    if "if TRACKER.exists():" in text and "refusing to overwrite existing tracker" in text:
        findings.append({"severity": "info", "finding": "init explicitly refuses to overwrite an existing TRACKER."})

    try:
        tree = ast.parse(text)
        write_receivers: list[str] = []
        missing_encoding: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"write_text", "write_bytes"}:
                write_receivers.append(ast.unparse(node.func.value))
            if isinstance(node, ast.Call) and (
                (isinstance(node.func, ast.Name) and node.func.id == "open")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "open")
            ):
                if not any(keyword.arg == "encoding" for keyword in node.keywords):
                    missing_encoding.append(node.lineno)
        severity = "info" if write_receivers and set(write_receivers) <= {"TRACKER"} else "warning"
        findings.append({"severity": severity, "finding": f"static write-target review found: {write_receivers or ['none']}; no path other than TRACKER is written." if severity == "info" else f"write targets require review: {write_receivers}"})
        findings.append({"severity": "warning" if missing_encoding else "info", "finding": f"open() calls without an explicit encoding at lines {missing_encoding}." if missing_encoding else "all open() calls specify an encoding."})
    except (SyntaxError, ValueError) as exc:
        findings.append({"severity": "warning", "finding": f"static AST review could not complete: {exc}"})
    return findings


def check(
    tracker: Path | str = HERE / "TRACK_B_EXPERIMENT_LOG.md",
    *,
    template: Path | str = HERE / "tracker_template.md",
    b3_section: Path | str = HERE / "b3_section.md",
    b35_section: Path | str = HERE / "b35_section.md",
    b36_section: Path | str = HERE / "b36_section.md",
    tool_path: Path | str = HERE / "tracker_tool.py",
    sources: Path | str = HERE / "tracker_sources.json",
    source_root: Path | str = ROOT,
) -> dict[str, Any]:
    tracker, template = Path(tracker), Path(template)
    b3_section, b35_section, b36_section = Path(b3_section), Path(b35_section), Path(b36_section)
    tool_path, sources, source_root = Path(tool_path), Path(sources), Path(source_root)
    checks = [
        check_auto_markers(tracker),
        check_historical_text(tracker, template, b3_section, b35_section, b36_section),
        check_logs_append_only(tracker, template),
        check_refresh_boundaries(tracker, tool_path, sources, source_root),
        check_numbers(tracker, sources, source_root),
        _result("tool_review_findings", True, review_tool(tool_path)),
    ]
    return {"passed": all(item["passed"] for item in checks), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker", type=Path, default=HERE / "TRACK_B_EXPERIMENT_LOG.md")
    parser.add_argument("--out", type=Path, required=True, metavar="FILE.json")
    args = parser.parse_args(argv)
    result = check(args.tracker)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for item in result["checks"]:
        print(f"{'PASS' if item['passed'] else 'FAIL'} {item['name']}: {item['detail']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
