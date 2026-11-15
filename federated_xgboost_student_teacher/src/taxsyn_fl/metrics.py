from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

def binary_metrics(y, score, weight=None):
    y, score = np.asarray(y), np.asarray(score)
    w = None if weight is None else np.asarray(weight)
    return {
        "auprc": float(average_precision_score(y, score, sample_weight=w)),
        "auroc": float(roc_auc_score(y, score, sample_weight=w)),
        "brier": float(np.average((score-y)**2, weights=w) if w is not None else brier_score_loss(y, score)),
    }

def capture_at_budget(gap, score, weight, budget: float):
    gap, score, weight = map(np.asarray, (gap, score, weight))
    n = max(1, int(np.ceil(budget * len(score))))
    idx = np.argsort(-score)[:n]
    total = np.sum(gap * weight)
    return float(np.sum(gap[idx] * weight[idx]) / total) if total > 0 else 0.0

def client_auprc(y, score, clients, weight=None):
    y, score, clients = np.asarray(y), np.asarray(score), np.asarray(clients)
    w = None if weight is None else np.asarray(weight)
    out = {}
    for c in sorted(set(clients.tolist())):
        m = clients == c
        if len(np.unique(y[m])) < 2:
            out[str(c)] = None
        else:
            out[str(c)] = float(average_precision_score(y[m], score[m], sample_weight=None if w is None else w[m]))
    valid = [v for v in out.values() if v is not None]
    return {"by_client": out, "macro": float(np.mean(valid)), "worst": float(np.min(valid))}


def topk_precision_recall(y, score, weight, budget: float):
    """Weighted precision / recall / F1 when the top ``budget`` fraction of rows is flagged.

    A fixed-budget cut needs no probability threshold, so no label (latent or observed) is used
    to choose an operating point.
    """
    y, score, w = (np.asarray(a, float) for a in (y, score, weight))
    n = max(1, int(np.ceil(budget * len(score))))
    sel = np.argsort(-score, kind="stable")[:n]
    tp = float(np.sum(w[sel] * y[sel]))
    flagged = float(np.sum(w[sel]))
    positives = float(np.sum(w * y))
    precision = tp / flagged if flagged > 0 else 0.0
    recall = tp / positives if positives > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"budget": budget, "precision": precision, "recall": recall, "f1": f1}


def client_report(y, score, clients, weight, gap):
    """Per-client AUPRC/AUROC/Brier/capture plus mean, worst and dispersion across clients."""
    y, score, clients, w, gap = (np.asarray(a) for a in (y, score, clients, weight, gap))
    per = {}
    for c in sorted(set(clients.tolist())):
        m = clients == c
        row = {"rows": int(m.sum()), "positives": int(y[m].sum())}
        if len(np.unique(y[m])) == 2:
            row.update(binary_metrics(y[m], score[m], w[m]))
        row["capture_1pct"] = capture_at_budget(gap[m], score[m], w[m], 0.01)
        row["capture_5pct"] = capture_at_budget(gap[m], score[m], w[m], 0.05)
        per[str(c)] = row
    out = {"by_client": per}
    for key in ("auprc", "auroc", "brier", "capture_1pct", "capture_5pct"):
        vals = np.array([r[key] for r in per.values() if key in r], float)
        if len(vals):
            worst = vals.max() if key == "brier" else vals.min()
            out[key] = {
                "mean": float(vals.mean()),
                "worst": float(worst),
                "std": float(vals.std(ddof=0)),
                "range": float(vals.max() - vals.min()),
            }
    return out
