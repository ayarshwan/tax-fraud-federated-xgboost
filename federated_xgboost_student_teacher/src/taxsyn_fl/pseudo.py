from __future__ import annotations
import numpy as np

def corrected_pseudo_target(base_score, audit_mask, observed_y, propensity, *, alpha=0.05, clip_q=0.975, normalize=False):
    """Cross-fitted selective-audit residual correction.

    base_score must be out-of-fold for audited observations. For unaudited observations it can be the
    average of the federated fold teachers. The correction uses only observed audit outcomes and the
    operational selection probability. Final targets are clipped to [0, 1].
    """
    m = np.asarray(base_score, float).copy()
    a = np.asarray(audit_mask, bool)
    y = np.asarray(observed_y, float)
    pi = np.asarray(propensity, float)
    z = m.copy()
    if not a.any(): return z
    w = 1.0 / np.clip(pi[a], 1e-6, 1.0)
    cap = np.quantile(w[np.isfinite(w)], clip_q)
    w = np.minimum(w, cap)
    if normalize:
        w = w / max(w.mean(), 1e-12)
    z[a] = m[a] + alpha * w * (y[a] - m[a])
    return np.clip(z, 0.0, 1.0)

def em_anchor(base_score, audit_mask, observed_y):
    z = np.asarray(base_score, float).copy()
    a = np.asarray(audit_mask, bool)
    z[a] = np.asarray(observed_y, float)[a]
    return np.clip(z, 0.0, 1.0)
