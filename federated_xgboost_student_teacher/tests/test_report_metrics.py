import numpy as np

from taxsyn_fl.metrics import client_report, topk_precision_recall


def test_topk_precision_recall_f1_by_hand():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1], float)
    s = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .1])
    r = topk_precision_recall(y, s, np.ones(10), 0.3)  # flags the top 3
    assert np.isclose(r["precision"], 2 / 3) and np.isclose(r["recall"], 2 / 3)
    assert np.isclose(r["f1"], 2 / 3)


def test_client_report_mean_worst_and_dispersion():
    rng = np.random.default_rng(0)
    clients = np.repeat(["A", "B", "C"], 400)
    y = (rng.random(1200) < 0.1).astype(int)
    good = y + rng.normal(0, 0.3, 1200)
    gap = y * 100.0
    rep = client_report(y, good, clients, np.ones(1200), gap)
    per = [rep["by_client"][c]["auprc"] for c in "ABC"]
    assert np.isclose(rep["auprc"]["mean"], np.mean(per))
    assert np.isclose(rep["auprc"]["worst"], min(per))
    assert np.isclose(rep["auprc"]["std"], np.std(per))
    assert rep["brier"]["worst"] == max(rep["by_client"][c]["brier"] for c in "ABC")
