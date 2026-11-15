from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ANALYSIS = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tracker_tool = _load("tracker_tool_b36", ANALYSIS / "tracker_tool.py")
integrity = _load("check_tracker_integrity_b36", ANALYSIS / "check_tracker_integrity.py")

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


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _block(name: str, body: str) -> str:
    return f"<!-- AUTO:{name} -->\n{body}\n<!-- /AUTO:{name} -->"


def _stub_overview_dependencies(monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    def fake_global(_path: Path) -> dict:
        return {"metrics": {"test_latent": {"auprc": 0.1}}}

    monkeypatch.setattr(tracker_tool, "read_global_run", fake_global)
    monkeypatch.setattr(tracker_tool, "read_b3", lambda _path: None)
    monkeypatch.setattr(tracker_tool, "_load_summary", lambda _src: None)
    return {"b1_run1": Path("b1"), "b2_run1": Path("b2")}


def test_overview_appends_b36_row_when_summary_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = _stub_overview_dependencies(monkeypatch)
    summary = _write(
        tmp_path / "b36_summary.json",
        json.dumps(
            {
                "fold_variability_summary": [
                    {"metric": "auroc", "mean": 0.9, "std": 0.01},
                    {"metric": "auprc", "mean": 0.456789, "std": 0.012345},
                ]
            }
        ),
    )
    src["b36_summary"] = summary

    table = tracker_tool.overview_table(src)

    assert "| B3.6 | CF-FSD fold-assignment sensitivity (5 fold seeds, training seed fixed) |" in table
    assert "`phase_b36_outputs/`" in table
    assert "AUPRC CF-FSD 0.4568+/-0.0123 across fold seeds (n=5, sample std)" in table


@pytest.mark.parametrize("source_value", [None, "missing.json"])
def test_overview_omits_b36_row_when_key_or_file_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_value: str | None
):
    src = _stub_overview_dependencies(monkeypatch)
    if source_value is not None:
        src["b36_summary"] = tmp_path / source_value

    assert "B3.6" not in tracker_tool.overview_table(src)


def _mini_setup(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "root"
    _write(root / "b1" / "metrics.json", json.dumps({"test_latent": {"auprc": 0.11114}}))
    _write(root / "b2" / "metrics.json", json.dumps({"test_latent": {"auprc": 0.22225}}))
    _write(
        root / "b35.csv",
        "model,metric,mean,std\nG_XGB_DIRECT,auprc,0.33335,0.01\nG_XGB_CF_FSD,auprc,0.44445,0.02\n",
    )
    _write(
        root / "b36.json",
        json.dumps({"fold_variability_summary": [{"metric": "auprc", "mean": 0.55555, "std": 0.00666}]}),
    )
    sources = _write(
        tmp_path / "tracker_sources.json",
        json.dumps(
            {
                "b1_run1": "b1",
                "b2_run1": "b2",
                "b35_summary": "b35.csv",
                "b36_summary": "b36.json",
            }
        ),
    )
    template = _write(
        tmp_path / "tracker_template.md",
        """# Mini tracker

## Overview

## Corrections log
| Date | Correction |
|---|---|
| 2026-01-01 | Baseline |

## Change log
| Date | Change |
|---|---|
| 2026-01-02 | Created |
""",
    )
    b3 = _write(tmp_path / "b3_section.md", "## Phase B3\nB3 preserved\n")
    b35 = _write(tmp_path / "b35_section.md", "## Phase B3.5\nB3.5 preserved\n")
    b36 = _write(
        tmp_path / "b36_section.md",
        "## Phase B3.6\nB3.6 preserved first line\nB3.6 preserved second line\n",
    )
    overview = "B1 0.1111 B2 0.2223 B3.5 Direct 0.3333 CF-FSD 0.4445 B3.6 0.5555 +/- 0.0067"
    generated = "\n".join(
        _block(name, overview if name == "overview" else f"generated {name}") for name in BLOCKS
    )
    tracker = _write(
        tmp_path / "TRACK_B_EXPERIMENT_LOG.md",
        f"""# Mini tracker

## Overview
{generated}

## Phase B3
B3 preserved

## Phase B3.5
B3.5 preserved

## Phase B3.6
B3.6 preserved first line
B3.6 preserved second line

## Corrections log
| Date | Correction |
|---|---|
| 2026-01-01 | Baseline |

## Change log
| Date | Change |
|---|---|
| 2026-01-02 | Created |
""",
    )
    tool = _write(
        tmp_path / "tracker_tool.py",
        """import json
from pathlib import Path
TRACKER = Path(__file__).with_name("TRACK_B_EXPERIMENT_LOG.md")
SOURCES = Path(__file__).with_name("tracker_sources.json")
ROOT = Path(__file__).parent / "root"
def load_sources():
    raw = json.loads(SOURCES.read_text(encoding="utf-8"))
    return {key: ROOT / value for key, value in raw.items()}
def refresh(src):
    return None
""",
    )
    return {
        "tracker": tracker,
        "template": template,
        "b3_section": b3,
        "b35_section": b35,
        "b36_section": b36,
        "tool_path": tool,
        "sources": sources,
        "source_root": root,
    }


def _named(result: dict, name: str) -> dict:
    return next(item for item in result["checks"] if item["name"] == name)


def test_checker_passes_clean_b36_mini_setup(tmp_path: Path):
    result = integrity.check(**_mini_setup(tmp_path))
    assert result["passed"], result


def test_checker_fails_when_b36_historical_line_is_deleted(tmp_path: Path):
    paths = _mini_setup(tmp_path)
    text = paths["tracker"].read_text(encoding="utf-8").replace("B3.6 preserved second line\n", "", 1)
    paths["tracker"].write_text(text, encoding="utf-8")

    result = integrity.check(**paths)

    assert not _named(result, "historical_text_preserved")["passed"]


def test_checker_fails_when_b36_overview_auprc_is_tampered(tmp_path: Path):
    paths = _mini_setup(tmp_path)
    text = paths["tracker"].read_text(encoding="utf-8").replace("B3.6 0.5555", "B3.6 9.9999")
    paths["tracker"].write_text(text, encoding="utf-8")

    result = integrity.check(**paths)

    assert not _named(result, "numbers_match_artifacts")["passed"]


def test_tool_review_flags_builtin_open_without_encoding(tmp_path: Path):
    tool = _write(tmp_path / "tool.py", "def read(path):\n    return open(path)\n")
    findings = integrity.review_tool(tool)
    assert any(item["severity"] == "warning" and "without an explicit encoding" in item["finding"] for item in findings)


def test_real_tracker_b36_smoke():
    section = ANALYSIS / "b36_section.md"
    sources_path = ANALYSIS / "tracker_sources.json"
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    summary_value = sources.get("b36_summary")
    summary = ANALYSIS.parents[1] / summary_value if isinstance(summary_value, str) else None
    if not section.exists() or summary is None or not summary.exists():
        pytest.skip("real B3.6 section/artifact not present yet")
    result = integrity.check()
    assert result["passed"], result
