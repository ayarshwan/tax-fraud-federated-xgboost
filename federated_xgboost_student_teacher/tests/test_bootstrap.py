import numpy as np
from sklearn.metrics import average_precision_score

from taxsyn_fl.bootstrap import clustered_ap_difference


def _brute_force_clustered_ap_difference(ids, y, score_a, score_b, weight=None, reps=200, seed=0):
    """Reference implementation using one np.flatnonzero(ids==u) scan per cluster — the
    approach clustered_ap_difference used before being rewritten to a single O(n) grouping
    pass. Kept here only to check the fast path returns identical results."""
    ids, y, a, b = np.asarray(ids), np.asarray(y), np.asarray(score_a), np.asarray(score_b)
    w = None if weight is None else np.asarray(weight)
    unique = np.unique(ids)
    rng = np.random.default_rng(seed)
    loc = {u: np.flatnonzero(ids == u) for u in unique}
    diffs = []
    for _ in range(reps):
        draw = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([loc[u] for u in draw])
        ww = None if w is None else w[idx]
        diffs.append(
            average_precision_score(y[idx], a[idx], sample_weight=ww)
            - average_precision_score(y[idx], b[idx], sample_weight=ww)
        )
    return np.asarray(diffs)


def test_clustered_ap_difference_matches_brute_force_reference():
    rng = np.random.default_rng(3)
    n = 250
    ids = rng.integers(0, 37, size=n)  # uneven, non-contiguous cluster sizes
    y = (rng.random(n) < 0.25).astype(int)
    score_a = rng.random(n)
    score_b = rng.random(n)
    fast = clustered_ap_difference(ids, y, score_a, score_b, reps=150, seed=7)
    ref = _brute_force_clustered_ap_difference(ids, y, score_a, score_b, reps=150, seed=7)
    # both draw clusters with the same seeded rng in the same np.unique(ids) order, so every
    # bootstrap replicate — not just the summary stats — must match exactly.
    np.testing.assert_allclose(fast["mean"], ref.mean())
    np.testing.assert_allclose([fast["lo"], fast["hi"]], [np.quantile(ref, 0.025), np.quantile(ref, 0.975)])


def test_clustered_ap_difference_is_near_zero_for_identical_scores():
    rng = np.random.default_rng(0)
    n = 200
    ids = rng.integers(0, 40, size=n)  # 40 clusters, several rows per cluster
    y = (rng.random(n) < 0.2).astype(int)
    score = rng.random(n)
    out = clustered_ap_difference(ids, y, score, score, reps=200, seed=1)
    assert out["lo"] <= 0.0 <= out["hi"]
    assert np.isclose(out["mean"], 0.0, atol=1e-9)
    assert out["reps"] == 200


def test_clustered_ap_difference_favors_the_better_ranker():
    rng = np.random.default_rng(0)
    n = 300
    ids = np.arange(n) % 60
    y = (rng.random(n) < 0.3).astype(int)
    good = np.where(y == 1, rng.uniform(0.6, 1.0, n), rng.uniform(0.0, 0.4, n))
    bad = rng.random(n)
    out = clustered_ap_difference(ids, y, good, bad, reps=200, seed=2)
    assert out["mean"] > 0
    assert out["lo"] > 0  # a clearly better ranker should not include zero in the CI
