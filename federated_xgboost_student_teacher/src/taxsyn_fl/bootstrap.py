from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score

def clustered_ap_difference(ids, y, score_a, score_b, weight=None, reps=500, seed=20260819):
    ids=np.asarray(ids); y=np.asarray(y); a=np.asarray(score_a); b=np.asarray(score_b)
    w=None if weight is None else np.asarray(weight)
    unique=np.unique(ids); rng=np.random.default_rng(seed); diffs=[]
    # sample clusters and include all rows from selected clusters, preserving multiplicity.
    # A single grouping pass (O(n)) rather than one np.flatnonzero(ids==u) scan per cluster
    # (O(n_clusters * n)) — the latter is minutes-to-hours slower once n_clusters and n both
    # reach the tens/hundreds of thousands, as with a full tax-unit-clustered test set.
    order=np.argsort(ids,kind="stable")
    sorted_ids=ids[order]
    boundaries=np.flatnonzero(np.r_[True,sorted_ids[1:]!=sorted_ids[:-1]])
    loc={sorted_ids[s]:order[s:e] for s,e in zip(boundaries,np.r_[boundaries[1:],len(ids)])}
    for _ in range(reps):
        draw=rng.choice(unique,size=len(unique),replace=True)
        idx=np.concatenate([loc[u] for u in draw])
        ww=None if w is None else w[idx]
        diffs.append(average_precision_score(y[idx],a[idx],sample_weight=ww)-average_precision_score(y[idx],b[idx],sample_weight=ww))
    arr=np.asarray(diffs)
    return {"mean":float(arr.mean()),"lo":float(np.quantile(arr,.025)),"hi":float(np.quantile(arr,.975)),"reps":reps}
