"""Pure cross-fitting bookkeeping for CF-FSD (no xgboost, so it is unit-testable anywhere).

Convention (identical to the historical ``pipeline.run_cf_fsd``): teacher ``f`` is trained on the
audited rows whose audit fold is **not** ``f``.  Therefore teacher ``f`` has never seen any audited
row of fold ``f`` and is the only teacher allowed to score them.
"""

from __future__ import annotations

import numpy as np


def teacher_training_rows(audit_global_idx: np.ndarray, audit_fold: np.ndarray, f: int) -> np.ndarray:
    """Global row positions teacher ``f`` trains on (all audited rows not in fold ``f``)."""
    idx = np.asarray(audit_global_idx)[np.asarray(audit_fold) != f]
    held = np.asarray(audit_global_idx)[np.asarray(audit_fold) == f]
    if np.intersect1d(idx, held).size:
        raise AssertionError(f"teacher {f}: training rows overlap its held-out fold")
    return idx


def assemble_base_scores(
    teacher_preds: np.ndarray, audit_global_idx: np.ndarray, audit_fold: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Combine K teacher score vectors into the CF-FSD base score.

    ``teacher_preds`` is ``(K, N)``: teacher ``f`` scored all ``N`` training rows.
    Audited row ``i`` in fold ``f`` takes teacher ``f``'s score (strict out-of-fold).
    Unaudited rows take the mean over the K teachers.  Returns ``(base, oof)`` where ``oof`` is
    aligned with ``audit_global_idx``.
    """
    P = np.asarray(teacher_preds, float)
    K, N = P.shape
    idx = np.asarray(audit_global_idx)
    fold = np.asarray(audit_fold)
    if idx.shape != fold.shape:
        raise ValueError("audit_global_idx and audit_fold must align")
    if not ((fold >= 0) & (fold < K)).all():
        raise ValueError("audit fold ids must be in [0, K)")
    if len(np.unique(idx)) != len(idx):
        raise ValueError("duplicate audited row positions")
    base = P.mean(axis=0)
    oof = P[fold, idx]  # row i of fold f -> teacher f
    base[idx] = oof
    # post-conditions: this is the leakage guarantee the tests also exercise
    assert np.array_equal(base[idx], oof)
    unaud = np.ones(N, bool)
    unaud[idx] = False
    assert np.allclose(base[unaud], P[:, unaud].mean(axis=0))
    return base, oof
