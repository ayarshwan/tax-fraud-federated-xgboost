import numpy as np

from taxsyn_fl.metrics import binary_metrics, capture_at_budget, client_auprc


def test_binary_metrics_perfect_separation():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_metrics(y, score)
    assert m["auprc"] == 1.0
    assert m["auroc"] == 1.0
    assert 0 <= m["brier"] < 0.1


def test_binary_metrics_accepts_weights():
    y = np.array([0, 1, 0, 1])
    score = np.array([0.2, 0.7, 0.3, 0.9])
    w = np.array([1.0, 1.0, 0.0, 1.0])  # a zero-weighted row must not change the result
    unweighted = binary_metrics(y[[0, 1, 3]], score[[0, 1, 3]])
    weighted = binary_metrics(y, score, w)
    assert np.isclose(weighted["auroc"], unweighted["auroc"])


def test_capture_at_budget_ranks_top_scores_first():
    gap = np.array([0, 0, 0, 100.0])
    score = np.array([0.1, 0.2, 0.3, 0.9])
    weight = np.ones(4)
    # the single positive-gap row is also the top-ranked score, so a 25% budget captures it all.
    assert capture_at_budget(gap, score, weight, 0.25) == 1.0
    # a 25% budget on the worst-ranked row captures nothing.
    inverted_score = np.array([0.9, 0.2, 0.3, 0.1])
    assert capture_at_budget(gap, inverted_score, weight, 0.25) == 0.0


def test_capture_at_budget_handles_zero_total_gap():
    gap = np.zeros(3)
    score = np.array([0.1, 0.5, 0.9])
    assert capture_at_budget(gap, score, np.ones(3), 0.5) == 0.0


def test_client_auprc_reports_by_client_macro_and_worst():
    y = np.array([0, 1, 0, 1, 0, 0])
    score = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.4])
    clients = np.array(["A", "A", "B", "B", "C", "C"])
    out = client_auprc(y, score, clients)
    assert out["by_client"]["A"] == 1.0
    assert out["by_client"]["B"] == 1.0
    # client C has no positive label, so it is excluded from macro/worst rather than crashing.
    assert out["by_client"]["C"] is None
    assert out["macro"] == 1.0
    assert out["worst"] == 1.0
