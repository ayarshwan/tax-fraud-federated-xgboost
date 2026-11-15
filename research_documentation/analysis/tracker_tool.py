#!/usr/bin/env python3
"""Maintenance tool for TRACK_B_EXPERIMENT_LOG.md (the living Track B research record).

Commands
  init     create the tracker with the B1/B2 backfill (+ B3 stub). REFUSES to overwrite an existing file.
  refresh  regenerate ONLY the machine-generated tables between <!-- AUTO:name --> markers
           (overview, cross-phase, and per-phase result tables) from the artifacts listed in
           tracker_sources.json. Hand-written text outside the markers is never touched.

All numbers are read from validated run artifacts (read-only); nothing is typed from memory.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # D:\taxfraudflpaper_claude
TRACKER = HERE / "TRACK_B_EXPERIMENT_LOG.md"
SOURCES = HERE / "tracker_sources.json"
STATES = ["CA", "FL", "IL", "NY", "TX"]


def rj(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def f(x, d=4):
    return "n/a" if x is None else f"{float(x):.{d}f}"


def load_sources() -> dict:
    s = rj(SOURCES)
    return {k: (ROOT / v if isinstance(v, str) else v) for k, v in s.items()}


# ------------------------------------------------------------------ readers
def read_global_run(run: Path) -> dict:
    """B1 (student) or B2 (direct) run directory -> normalised dict."""
    m = rj(run / "metrics.json")
    man = rj(run / "run_manifest.json")
    c = m["test_clients"]
    model = "models/student.json" if (run / "models/student.json").exists() else "models/direct.json"
    mp = run / model
    import hashlib
    sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    return {
        "metrics": m, "manifest": man, "clients": c, "model_path": model, "model_sha": sha,
        "model_bytes": mp.stat().st_size, "total_s": man["timings_seconds"]["total_s"],
        "worst_auprc": c["auprc"]["worst"],
    }


def read_b3(run: Path) -> dict | None:
    if not (run / "metrics.json").exists():
        return None
    m = rj(run / "metrics.json")
    summ = rj(run / "training_summary.json")
    man = rj(run / "run_manifest.json")
    return {"metrics": m, "summary": summ, "manifest": man}


# ------------------------------------------------------------------ tables
def tbl(headers, rows, align=None):
    align = align or ["l"] + ["r"] * (len(headers) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(sep) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def global_overall_table(g: dict) -> str:
    m = g["metrics"]
    t1, t5 = m["test_topk"]["1pct"], m["test_topk"]["5pct"]
    rows = [
        ["AUPRC", f(m["test_latent"]["auprc"])], ["AUROC", f(m["test_latent"]["auroc"])],
        ["Brier", f(m["test_latent"]["brier"], 5)],
        ["Top-1% precision / recall / F1", f"{f(t1['precision'],3)} / {f(t1['recall'],3)} / {f(t1['f1'],3)}"],
        ["Top-5% precision / recall / F1", f"{f(t5['precision'],3)} / {f(t5['recall'],3)} / {f(t5['f1'],3)}"],
        ["Capture@1%", f(m["capture"]["1pct"], 3)], ["Capture@5%", f(m["capture"]["5pct"], 3)],
        ["Validation AUPRC (2023)", f(m["validation_latent"]["auprc"])],
    ]
    return tbl(["Metric", "Value"], rows)


def global_state_table(g: dict) -> str:
    c = g["clients"]
    rows = []
    for s in STATES:
        r = c["by_client"][s]
        rows.append([s, f(r["auprc"]), f(r["auroc"]), f(r["brier"], 5), f(r["capture_1pct"], 3), f(r["capture_5pct"], 3)])
    a = c["auprc"]
    rows.append(["**mean / worst / std / range (AUPRC)**", f"{f(a['mean'])} / {f(a['worst'])} / {f(a['std'])} / {f(a['range'],3)}", "", "", "", ""])
    return tbl(["State", "AUPRC", "AUROC", "Brier", "Capture@1%", "Capture@5%"], rows)


def overview_table(src: dict) -> str:
    b1 = read_global_run(src["b1_run1"])
    b2 = read_global_run(src["b2_run1"])
    rows = [
        ["B1", "CF-FSD Teacher-Student FedXGBoost", "PASS", "`student.json` (G_XGB_CF_FSD)", f"AUPRC {f(b1['metrics']['test_latent']['auprc'])}"],
        ["B2", "Direct FedXGBoost", "PASS", "`direct.json` (G_XGB_DIRECT)", f"AUPRC {f(b2['metrics']['test_latent']['auprc'])}"],
    ]
    b3 = read_b3(src["b3_run1"]) if "b3_run1" in src else None
    if b3:
        c = b3["metrics"]["centralized"]
        agg = b3["metrics"]["local"]["aggregate_auprc"]
        rows.append(["B3", "Local (x5) + Centralized XGBoost references", src.get("b3_status", "COMPLETE"),
                     "`local_*.json`, `centralized.json`",
                     f"C_XGB AUPRC {f(c['test_latent']['auprc'])}; local own-state AUPRC mean {f(agg['mean'])}"])
    else:
        rows.append(["B3", "Local (x5) + Centralized XGBoost references", "IN PROGRESS", "pending", "pending"])
    sm = _load_summary(src)
    if sm:
        d, c = sm[("G_XGB_DIRECT", "auprc")], sm[("G_XGB_CF_FSD", "auprc")]
        rows.append(["B3.5", "Multi-seed training robustness (5 seeds)", "COMPLETE", "`phase_b35_outputs/`",
                     f"AUPRC Direct {float(d['mean']):.4f}+/-{float(d['std']):.4f}, CF-FSD {float(c['mean']):.4f}+/-{float(c['std']):.4f}"])
    b36_path = src.get("b36_summary")
    if b36_path and Path(b36_path).exists():
        b36 = next(item for item in rj(Path(b36_path))["fold_variability_summary"] if item["metric"] == "auprc")
        rows.append(["B3.6", "CF-FSD fold-assignment sensitivity (5 fold seeds, training seed fixed)", "COMPLETE",
                     "`phase_b36_outputs/`",
                     f"AUPRC CF-FSD {float(b36['mean']):.4f}+/-{float(b36['std']):.4f} across fold seeds (n=5, sample std)"])
    return tbl(["Phase", "Experiment", "Status", "Final Artifact", "Main Result"], rows, ["l", "l", "l", "l", "l"])


def crossphase_table(src: dict) -> str:
    rows = []
    b3 = read_b3(src["b3_run1"]) if "b3_run1" in src else None
    if b3:
        for s in STATES:
            o = b3["metrics"]["local"]["own_state"][s]
            sm = b3["summary"]["models"][s]
            rows.append([f"L_XGB_{s} (own state only)", f(o["auprc"]), f(o["auroc"]), f(o["brier"], 4), f(o["capture_1pct"], 3),
                         f(o["capture_5pct"], 3), "n/a", f"{sm['train_seconds']:.1f} s"])
    for name, key in (("G_XGB_DIRECT", "b2_run1"), ("G_XGB_CF_FSD", "b1_run1")):
        g = read_global_run(src[key])
        m = g["metrics"]
        rows.append([name, f(m["test_latent"]["auprc"]), f(m["test_latent"]["auroc"]), f(m["test_latent"]["brier"], 4),
                     f(m["capture"]["1pct"], 3), f(m["capture"]["5pct"], 3), f(g["worst_auprc"]), f"{g['total_s']:.0f} s"])
    if b3:
        c = b3["metrics"]["centralized"]
        rows.append(["C_XGB (reference, not a deployment)", f(c["test_latent"]["auprc"]), f(c["test_latent"]["auroc"]),
                     f(c["test_latent"]["brier"], 4), f(c["capture"]["1pct"], 3), f(c["capture"]["5pct"], 3),
                     f(c["test_clients"]["auprc"]["worst"]), f"{b3['summary']['models']['centralized']['train_seconds']:.1f} s"])
    else:
        rows.append(["C_XGB", "pending", "pending", "pending", "pending", "pending", "pending", "pending"])
    head = ["Model", "AUPRC", "AUROC", "Brier", "Cap@1", "Cap@5", "Worst State AUPRC", "Runtime"]
    note = ("\nLocal rows are evaluated on their own state's test rows only (top-k budgets are fractions of that state's rows); "
            "they are not comparable to the pooled rows and no pooled local average is reported. Runtime = pipeline total for "
            "global methods, training time for B3 models.")
    out = tbl(head, rows) + note
    if _load_summary(src):
        out += ("\n\nMulti-seed (Phase B3.5, 5 pre-declared XGBoost seeds; mean +/- sample std):\n\n"
                + b35_multiseed_table(src))
    return out


def b3_results_blocks(src: dict) -> str:
    b3 = read_b3(src["b3_run1"]) if "b3_run1" in src else None
    if not b3:
        return "_B3 results pending._"
    m = b3["metrics"]
    own = m["local"]["own_state"]
    rows = []
    for s in STATES:
        o = own[s]
        t1, t5 = o["top1pct"], o["top5pct"]
        sm = b3["summary"]["models"][s]
        rows.append([s, f"{sm['training_rows']} / {sm['positives']}", f(o["auprc"]), f(o["auroc"]), f(o["brier"], 5),
                     f"{f(t1['precision'],3)} / {f(t1['recall'],3)} / {f(t1['f1'],3)}",
                     f"{f(t5['precision'],3)} / {f(t5['recall'],3)} / {f(t5['f1'],3)}",
                     f(o["capture_1pct"], 3), f(o["capture_5pct"], 3), "yes" if sm["low_positive_warning"] else "no"])
    a = m["local"]["aggregate_auprc"]
    local_tbl = tbl(["State", "Audited rows / positives", "AUPRC", "AUROC", "Brier", "Top-1% P/R/F1", "Top-5% P/R/F1", "Cap@1", "Cap@5", "Low-positive flag"], rows)
    local_tbl += f"\n\nOwn-state AUPRC aggregate: mean {f(a['mean'])}, worst {f(a['worst'])}, std {f(a['std'])}, range {f(a['range'],3)}."
    xs = m["local"]["cross_state_auprc"]
    cross = tbl(["train \\ test"] + STATES, [[tr] + [f(xs[tr][te]) for te in STATES] for tr in STATES])
    cg = {"metrics": {"test_latent": m["centralized"]["test_latent"], "test_topk": m["centralized"]["test_topk"],
                      "capture": m["centralized"]["capture"], "validation_latent": m["centralized"]["validation_latent"]},
          "clients": m["centralized"]["test_clients"]}
    return ("#### Local models (own-state evaluation)\n\n" + local_tbl +
            "\n\n#### Cross-state AUPRC matrix (rows: training state; columns: test state; diagonal = own-state)\n\n" + cross +
            "\n\n#### Centralized reference C_XGB (overall)\n\n" + global_overall_table(cg) +
            "\n\n#### Centralized reference C_XGB (per state)\n\n" + global_state_table(cg))


def _load_summary(src):
    import csv
    path = src.get("b35_summary")
    if not path or not Path(path).exists():
        return None
    out = {}
    for r in csv.DictReader(open(path, encoding="utf8")):
        out[(r["model"], r["metric"])] = r
    return out


def b35_multiseed_table(src: dict) -> str:
    sm = _load_summary(src)
    if sm is None:
        return "_B3.5 multi-seed results pending._"
    cols = [("auprc", "AUPRC", 4), ("auroc", "AUROC", 4), ("brier", "Brier", 5), ("capture_1pct", "Cap@1", 3),
            ("capture_5pct", "Cap@5", 3), ("worst_state_auprc", "Worst-state AUPRC", 4)]
    rows = []
    for model in ("G_XGB_DIRECT", "G_XGB_CF_FSD", "C_XGB"):
        cells = []
        for key, _label, d in cols:
            r = sm[(model, key)]
            cells.append(f"{float(r['mean']):.{d}f} +/- {float(r['std']):.{d}f}")
        rows.append([model] + cells)
    head = ["Model (5 seeds, mean +/- sample std)"] + [c[1] for c in cols]
    return tbl(head, rows)


BLOCKS_EXTRA = {"b35_multiseed": b35_multiseed_table}


BLOCKS = {
    "overview": overview_table, "crossphase": crossphase_table,
    "b1_overall": lambda s: global_overall_table(read_global_run(s["b1_run1"])),
    "b1_states": lambda s: global_state_table(read_global_run(s["b1_run1"])),
    "b2_overall": lambda s: global_overall_table(read_global_run(s["b2_run1"])),
    "b2_states": lambda s: global_state_table(read_global_run(s["b2_run1"])),
    "b3_results": b3_results_blocks,
}
BLOCKS.update(BLOCKS_EXTRA)


def render_block(name: str, src: dict) -> str:
    return f"<!-- AUTO:{name} -->\n{BLOCKS[name](src)}\n<!-- /AUTO:{name} -->"


def refresh(src: dict) -> None:
    text = TRACKER.read_text(encoding="utf-8")
    n = 0
    for name in BLOCKS:
        pat = re.compile(rf"<!-- AUTO:{name} -->.*?<!-- /AUTO:{name} -->", re.S)
        if pat.search(text):
            text = pat.sub(lambda _m: render_block(name, src), text)
            n += 1
    TRACKER.write_text(text, encoding="utf-8")
    print(f"refreshed {n} auto blocks in {TRACKER}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["init", "refresh"])
    a = ap.parse_args()
    src = load_sources()
    if a.command == "refresh":
        refresh(src)
        return 0
    if TRACKER.exists():
        sys.exit(f"refusing to overwrite existing tracker: {TRACKER} (use 'refresh' or edit by hand)")
    template = (HERE / "tracker_template.md").read_text(encoding="utf-8")
    TRACKER.write_text(template, encoding="utf-8")
    refresh(src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
