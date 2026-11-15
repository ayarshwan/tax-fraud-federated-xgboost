from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ANALYSIS = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_tracker_integrity", ANALYSIS / "check_tracker_integrity.py")
assert SPEC and SPEC.loader
integrity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(integrity)


BLOCKS = (
    "overview",
    "crossphase",
    "b1_overall",
    "b1_states",
    "b2_overall",
    "b2_states",
    "b3_results",
    "b35_multiseed",
)


def _block(name: str, body: str | None = None) -> str:
    return f"<!-- AUTO:{name} -->\n{body or 'generated ' + name}\n<!-- /AUTO:{name} -->"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _fixture(tmp_path: Path) -> dict[str, Path]:
    template = _write(
        tmp_path / "tracker_template.md",
        """# Mini tracker

## How this file is maintained
- Keep historical prose.

## Overview
<!-- AUTO:overview -->
<!-- /AUTO:overview -->

## Shared definitions
| Term | Meaning |
|---|---|
| Test | Stable |

## Phase B1
stable prose
<!-- AUTO:b1_overall -->
<!-- /AUTO:b1_overall -->
<!-- AUTO:b1_states -->
<!-- /AUTO:b1_states -->

## Phase B2
first ordered line
second ordered line
<!-- AUTO:b2_overall -->
<!-- /AUTO:b2_overall -->
<!-- AUTO:b2_states -->
<!-- /AUTO:b2_states -->

## Phase B3: stub
This stub is intentionally exempt.

## Corrections log
| Date | Correction |
|---|---|
| 2026-01-01 | Baseline correction |

## Change log
| Date | Change |
|---|---|
| 2026-01-02 | Created |
""",
    )
    b3 = _write(
        tmp_path / "b3_section.md",
        """## Phase B3: complete
B3 historical prose
<!-- AUTO:b3_results -->
old generated text
<!-- /AUTO:b3_results -->
B3 conclusion
""",
    )
    b35 = _write(
        tmp_path / "b35_section.md",
        """## Phase B3.5: complete
B3.5 historical prose
<!-- AUTO:b35_multiseed -->
old generated text
<!-- /AUTO:b35_multiseed -->
B3.5 conclusion
""",
    )

    root = tmp_path / "root"
    for run, value in (("b1", 0.11114), ("b2", 0.22225)):
        _write(root / run / "metrics.json", json.dumps({"test_latent": {"auprc": value}}))
    _write(
        root / "summary.csv",
        "model,metric,mean,std\nG_XGB_DIRECT,auprc,0.33335,0.01\nG_XGB_CF_FSD,auprc,0.44445,0.02\n",
    )
    sources = _write(
        tmp_path / "tracker_sources.json",
        json.dumps({"b1_run1": "b1", "b2_run1": "b2", "b35_summary": "summary.csv"}),
    )
    overview = (
        "B1 AUPRC 0.1111; B2 AUPRC 0.2223; "
        "B3.5 Direct AUPRC 0.3333; B3.5 CF-FSD AUPRC 0.4445"
    )
    tracker = _write(
        tmp_path / "TRACK_B_EXPERIMENT_LOG.md",
        """# Mini tracker

## How this file is maintained
- Keep historical prose.

## Overview
{overview}

{crossphase}

## Shared definitions
| Term | Meaning |
|---|---|
| Test | Stable |

## Phase B1
stable prose
{b1_overall}
{b1_states}

## Phase B2
first ordered line
second ordered line
{b2_overall}
{b2_states}

## Phase B3: complete
B3 historical prose
{b3_results}
B3 conclusion

## Phase B3.5: complete
B3.5 historical prose
{b35_multiseed}
B3.5 conclusion

## Corrections log
| Date | Correction |
|---|---|
| 2026-01-01 | Baseline correction |
| 2026-02-01 | Appended correction |

## Change log
| Date | Change |
|---|---|
| 2026-01-02 | Created |
| 2026-02-02 | Refreshed |
""".format(overview=_block("overview", overview), **{name: _block(name) for name in BLOCKS if name != "overview"}),
    )

    tool = _write(
        tmp_path / "tracker_tool.py",
        """import json
import re
from pathlib import Path
TRACKER = Path(__file__).with_name("TRACK_B_EXPERIMENT_LOG.md")
SOURCES = Path(__file__).with_name("tracker_sources.json")
ROOT = Path(__file__).parent / "root"
BLOCKS = {name: None for name in %r}
def load_sources():
    raw = json.loads(SOURCES.read_text(encoding="utf-8"))
    return {key: ROOT / value for key, value in raw.items()}
def refresh(src):
    text = TRACKER.read_text(encoding="utf-8")
    overview = "B1 AUPRC 0.1111; B2 AUPRC 0.2223; B3.5 Direct AUPRC 0.3333; B3.5 CF-FSD AUPRC 0.4445"
    for name in BLOCKS:
        body = overview if name == "overview" else "generated " + name
        replacement = "<!-- AUTO:" + name + " -->\\n" + body + "\\n<!-- /AUTO:" + name + " -->"
        text = re.sub(r"<!-- AUTO:" + name + r" -->.*?<!-- /AUTO:" + name + r" -->", replacement, text, flags=re.S)
    TRACKER.write_text(text, encoding="utf-8")
""" % (BLOCKS,),
    )
    return {
        "tracker": tracker,
        "template": template,
        "b3_section": b3,
        "b35_section": b35,
        "b36_section": tmp_path / "absent_b36_section.md",
        "tool_path": tool,
        "sources": sources,
        "source_root": root,
    }


def _run(paths: dict[str, Path]):
    return integrity.check(**paths)


def _named(result: dict, name: str) -> dict:
    return next(item for item in result["checks"] if item["name"] == name)


def test_clean_mini_tracker_passes_every_check(tmp_path: Path):
    result = _run(_fixture(tmp_path))
    assert result["passed"], result
    assert all(item["passed"] for item in result["checks"])


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("stable prose\n", ""),
        ("first ordered line\nsecond ordered line", "second ordered line\nfirst ordered line"),
    ],
)
def test_historical_text_detects_deleted_or_reordered_lines(tmp_path: Path, old: str, new: str):
    paths = _fixture(tmp_path)
    paths["tracker"].write_text(paths["tracker"].read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    result = _run(paths)
    assert not _named(result, "historical_text_preserved")["passed"]


def _replace_approved_template_line(paths: dict[str, Path], replacement: str) -> str:
    prefix = integrity.APPROVED_EDITS[0]["template_prefix"]
    template_text = paths["template"].read_text(encoding="utf-8")
    template_text = template_text.replace("- Keep historical prose.", f"{prefix} original text.")
    paths["template"].write_text(template_text, encoding="utf-8")
    tracker_text = paths["tracker"].read_text(encoding="utf-8")
    original = f"{prefix} original text."
    paths["tracker"].write_text(tracker_text.replace("- Keep historical prose.", replacement), encoding="utf-8")
    return original


def test_approved_edit_without_log_entry_still_fails(tmp_path: Path):
    paths = _fixture(tmp_path)
    original = _replace_approved_template_line(paths, "- Phases B1 through B3.5 are frozen.")
    result = integrity.check_historical_text(
        paths["tracker"], paths["template"], paths["b3_section"], paths["b35_section"]
    )
    assert not result["passed"]
    assert f"missing line tracker_template.md:4: {original}" in result["detail"]["errors"]


def test_approved_edit_with_corrections_log_entry_passes_and_is_reported(tmp_path: Path):
    paths = _fixture(tmp_path)
    _replace_approved_template_line(paths, "- Phases B1 through B3.5 are frozen.")
    tracker_text = paths["tracker"].read_text(encoding="utf-8").replace(
        "| 2026-02-01 | Appended correction |",
        "| 2026-02-01 | maintenance rule edit |",
    )
    paths["tracker"].write_text(tracker_text, encoding="utf-8")
    result = integrity.check_historical_text(
        paths["tracker"], paths["template"], paths["b3_section"], paths["b35_section"]
    )
    assert result["passed"], result
    assert any(
        "frozen-phase list extended to B3 and B3.5" in item
        for item in result["detail"]["approved_edits"]
    )


def test_approved_edit_log_substring_in_body_does_not_approve(tmp_path: Path):
    paths = _fixture(tmp_path)
    _replace_approved_template_line(
        paths,
        "- Phases B1 through B3.5 are frozen; maintenance rule edit.",
    )
    result = integrity.check_historical_text(
        paths["tracker"], paths["template"], paths["b3_section"], paths["b35_section"]
    )
    assert not result["passed"]
    assert not result["detail"]["approved_edits"]


def test_unbalanced_marker_fails(tmp_path: Path):
    paths = _fixture(tmp_path)
    text = paths["tracker"].read_text(encoding="utf-8").replace("<!-- /AUTO:b2_states -->", "")
    paths["tracker"].write_text(text, encoding="utf-8")
    assert not _named(_run(paths), "auto_markers_balanced")["passed"]


def test_removed_corrections_row_fails(tmp_path: Path):
    paths = _fixture(tmp_path)
    text = paths["tracker"].read_text(encoding="utf-8").replace("| 2026-01-01 | Baseline correction |\n", "")
    paths["tracker"].write_text(text, encoding="utf-8")
    assert not _named(_run(paths), "corrections_log_append_only")["passed"]


def test_refresh_modifying_outside_text_fails(tmp_path: Path):
    paths = _fixture(tmp_path)
    tool = paths["tool_path"]
    text = tool.read_text(encoding="utf-8").replace(
        'text = TRACKER.read_text(encoding="utf-8")',
        'text = TRACKER.read_text(encoding="utf-8").replace("stable prose", "changed prose")',
    )
    tool.write_text(text, encoding="utf-8")
    assert not _named(_run(paths), "refresh_only_touches_auto_blocks")["passed"]


def test_tampered_overview_number_fails(tmp_path: Path):
    paths = _fixture(tmp_path)
    text = paths["tracker"].read_text(encoding="utf-8").replace("B1 AUPRC 0.1111", "B1 AUPRC 9.9999")
    paths["tracker"].write_text(text, encoding="utf-8")
    assert not _named(_run(paths), "numbers_match_artifacts")["passed"]


def test_real_tracker_passes_full_integrity_check():
    result = integrity.check()
    assert result["passed"], result
