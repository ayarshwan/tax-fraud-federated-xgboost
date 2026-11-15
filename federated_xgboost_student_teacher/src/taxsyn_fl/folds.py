from __future__ import annotations
import numpy as np
import pandas as pd

def balanced_audit_folds(audits: pd.DataFrame, client_col: str, target_col: str, n_folds: int = 5, seed: int = 20260819) -> np.ndarray:
    """Balance rare positives across folds within client, then distribute negatives evenly.

    Only observed audit labels and client IDs are used. No latent evaluator labels enter fold construction.
    """
    rng = np.random.default_rng(seed)
    fold = np.full(len(audits), -1, dtype=np.int16)
    work = audits.reset_index(drop=True)
    for _, idx in work.groupby(client_col, observed=True).groups.items():
        idx = np.asarray(list(idx), dtype=int)
        pos = idx[work.loc[idx, target_col].to_numpy(int) == 1]
        neg = idx[work.loc[idx, target_col].to_numpy(int) == 0]
        rng.shuffle(pos); rng.shuffle(neg)
        for j, row in enumerate(pos): fold[row] = j % n_folds
        # start negatives at least-populated fold for this client
        counts = np.bincount(fold[idx][fold[idx] >= 0], minlength=n_folds)
        for row in neg:
            f = int(np.argmin(counts))
            fold[row] = f; counts[f] += 1
    assert (fold >= 0).all()
    return fold
