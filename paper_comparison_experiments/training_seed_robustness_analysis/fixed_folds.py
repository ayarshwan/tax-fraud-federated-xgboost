"""Scoped decoupling of the B1 audit-fold seed from its XGBoost seed."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import taxsyn_fl.pipeline as pipeline


@contextmanager
def fixed_fold_seed(fold_seed: int) -> Iterator[None]:
    """Force B1 fold construction to use ``fold_seed`` and always restore it."""
    original = pipeline.balanced_audit_folds

    def fixed(audits, client_col, target_col, n_folds=5, seed=20260819):
        del seed
        return original(
            audits, client_col, target_col, n_folds=n_folds, seed=fold_seed
        )

    pipeline.balanced_audit_folds = fixed
    try:
        yield
    finally:
        pipeline.balanced_audit_folds = original
