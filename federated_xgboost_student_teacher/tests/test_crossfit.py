"""Teacher-leakage guarantees of the CF-FSD cross-fit (pure numpy; no xgboost needed)."""
import numpy as np
import pytest

from taxsyn_fl.crossfit import assemble_base_scores, teacher_training_rows
from taxsyn_fl.folds import balanced_audit_folds


def _setup(K=5, N=200, A=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(N, size=A, replace=False))
    fold = np.arange(A) % K
    rng.shuffle(fold)
    return K, N, idx, fold


def test_teacher_never_trains_on_its_own_held_out_fold_and_folds_partition_audits():
    K, N, idx, fold = _setup()
    for f in range(K):
        train_rows = teacher_training_rows(idx, fold, f)
        held = idx[fold == f]
        assert np.intersect1d(train_rows, held).size == 0
        assert np.array_equal(np.sort(np.concatenate([train_rows, held])), idx)


def test_audited_rows_get_strict_out_of_fold_score_and_unaudited_get_mean():
    K, N, idx, fold = _setup()
    # sentinel: teacher f predicts the constant f/10 everywhere -> provenance is visible in the value
    P = np.tile((np.arange(K) / 10.0)[:, None], (1, N))
    base, oof = assemble_base_scores(P, idx, fold)
    assert np.allclose(base[idx], fold / 10.0)            # row in fold f <- teacher f only
    assert np.allclose(oof, fold / 10.0)
    unaud = np.setdiff1d(np.arange(N), idx)
    assert np.allclose(base[unaud], P.mean(axis=0)[unaud])  # unaudited <- ensemble mean


def test_oof_score_does_not_depend_on_other_teachers():
    K, N, idx, fold = _setup()
    rng = np.random.default_rng(1)
    P = rng.random((K, N))
    base1, _ = assemble_base_scores(P, idx, fold)
    P2 = P.copy()
    for i, f in zip(idx, fold):          # corrupt every teacher except the legal one for that row
        for g in range(K):
            if g != f:
                P2[g, i] = 99.0
    base2, _ = assemble_base_scores(P2, idx, fold)
    assert np.allclose(base1[idx], base2[idx])


def test_invalid_fold_ids_and_duplicate_rows_are_rejected():
    K, N, idx, fold = _setup()
    P = np.zeros((K, N))
    with pytest.raises(ValueError):
        assemble_base_scores(P, idx, np.full_like(fold, K))
    with pytest.raises(ValueError):
        assemble_base_scores(P, np.r_[idx[:-1], idx[0]], fold)


def test_balanced_folds_spread_rare_positives_within_each_client():
    import pandas as pd

    rng = np.random.default_rng(3)
    rows = []
    for c, pos in (("CA", 10), ("FL", 6), ("IL", 2)):
        n = 80
        y = np.zeros(n, int)
        y[:pos] = 1
        rows.append(pd.DataFrame({"client_id": c, "y": y}))
    df = pd.concat(rows, ignore_index=True)
    fold = balanced_audit_folds(df, "client_id", "y", n_folds=5, seed=7)
    for c, g in df.groupby("client_id"):
        pos_folds = np.bincount(fold[g.index][g.y.to_numpy() == 1], minlength=5)
        assert pos_folds.max() - pos_folds.min() <= 1   # rare positives never pile into one fold
    assert set(fold) == set(range(5))
