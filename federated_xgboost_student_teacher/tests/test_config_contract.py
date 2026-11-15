import json

import pytest

from taxsyn_fl.config import ReleaseExpect, load_config, verify_release


def _release(tmp_path, **over):
    tables = tmp_path / "shard=000" / "tables"
    tables.mkdir(parents=True)
    m = {
        "release_id": "release_x", "release_hash": "abc", "tax_unit_count": 100,
        "states": ["CA", "FL"], "years": [2019, 2020], "authoritative_release": False,
        "validation": {"passed": True},
    }
    m.update(over)
    (tmp_path / "shard=000" / "manifest.json").write_text(json.dumps(m))
    return tables


def test_release_contract_passes_and_reports_ids(tmp_path):
    t = _release(tmp_path)
    got = verify_release(t, ReleaseExpect("release_x", 100, 700, ["FL", "CA"], [2019, 2020]), 700)
    assert got["release_id"] == "release_x" and got["rows"] == 700


@pytest.mark.parametrize(
    "expect,rows,msg",
    [
        (ReleaseExpect(release_id="other"), None, "release_id"),
        (ReleaseExpect(states=["CA"]), None, "states"),
        (ReleaseExpect(years=[2019]), None, "years"),
        (ReleaseExpect(rows=5), 7, "panel rows"),
    ],
)
def test_release_contract_violations_fail_closed(tmp_path, expect, rows, msg):
    with pytest.raises(ValueError, match=msg):
        verify_release(_release(tmp_path), expect, rows)


def test_failed_release_validation_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="validation"):
        verify_release(_release(tmp_path, validation={"passed": False}), ReleaseExpect(), None)


def test_load_config_expands_env_and_rejects_unknown_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("TAXSYN_TABLES", "/data/tables")
    p = tmp_path / "c.yaml"
    p.write_text("run_name: r\ntables: ${TAXSYN_TABLES}\nfolds: 3\n")
    cfg = load_config(p)
    assert cfg.tables.replace("\\", "/") == "/data/tables" and cfg.folds == 3
    assert len(cfg.sha256()) == 64
    p.write_text("run_name: r\ntables: /x\nbogus: 1\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(p)


def test_unresolved_env_variable_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("TAXSYN_TABLES", raising=False)
    p = tmp_path / "c.yaml"
    p.write_text("run_name: r\ntables: ${TAXSYN_TABLES}\n")
    with pytest.raises(ValueError, match="unresolved"):
        load_config(p)


def test_committed_standard_config_loads(monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("TAXSYN_TABLES", "/x")
    cfg = load_config(Path(__file__).parents[1] / "configs" / "b1_state5_standard.yaml")
    assert cfg.release.release_id == "release_f5259db6d22eca02" and cfg.topology == "state5"
