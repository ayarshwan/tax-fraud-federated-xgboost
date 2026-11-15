from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from .data import load_panel, prospective_masks, operational_audit_mask
from .features import FULL54, MONETARY_FOR_DELTAS
from .history import add_causal_history
from .clients import assign_clients
from .encoding import encode_frame, fit_category_maps
from .federated_xgb import train_federated
from .pipeline import DEFAULT_PARAMS, _make_arrays
from .metrics import binary_metrics, capture_at_budget, client_auprc

def run_direct(tables_root,out_dir,topology="state5",rounds=160,teacher_pos_scale=1.0,tls=None):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    df=load_panel(tables_root); df,cols=add_causal_history(df,FULL54,MONETARY_FOR_DELTAS); m=prospective_masks(df)
    tr=df.loc[m["train"]].copy(); va=df.loc[m["validation"]].copy(); te=df.loc[m["test"]].copy()
    for x in (tr,va,te): x["client_id"]=assign_clients(x,topology)
    maps=fit_category_maps(tr,cols); Xtr,_=encode_frame(tr,cols,maps); Xva,_=encode_frame(va,cols,maps); Xte,_=encode_frame(te,cols,maps)
    a=operational_audit_mask(tr).to_numpy(); idx=np.flatnonzero(a)
    w=1/np.clip(tr.iloc[idx]["operational_selection_probability"].to_numpy(float),1e-6,1); w=np.minimum(w,np.quantile(w,.975))
    params=dict(DEFAULT_PARAMS); params["scale_pos_weight"]=float(teacher_pos_scale)
    model=train_federated(_make_arrays(Xtr[idx],tr.iloc[idx]["observed_positive_gap"].to_numpy(float),w,tr.iloc[idx]["client_id"].to_numpy()),params,rounds,out/"direct.json",tls=tls)
    pv=model.predict(xgb.DMatrix(Xva)); pt=model.predict(xgb.DMatrix(Xte))
    res={"config":{"topology":topology,"rounds":rounds,"teacher_pos_scale":teacher_pos_scale},"validation_latent":binary_metrics(va.latent_positive_gap,pv,va.panel_weight),"test_latent":binary_metrics(te.latent_positive_gap,pt,te.panel_weight),"test_clients":client_auprc(te.latent_positive_gap,pt,te.client_id,te.panel_weight),"capture":{"1pct":capture_at_budget(te.true_tax_gap_amount,pt,te.panel_weight,.01),"5pct":capture_at_budget(te.true_tax_gap_amount,pt,te.panel_weight,.05)}}
    pd.DataFrame({"tax_unit_id":te["tax_unit_id"],"tax_year":te["tax_year"],"client_id":te["client_id"],"latent_positive_gap":te["latent_positive_gap"],"true_tax_gap_amount":te["true_tax_gap_amount"],"panel_weight":te["panel_weight"],"score":pt}).to_parquet(out/"test_predictions.parquet",index=False)
    (out/"metrics.json").write_text(json.dumps(res,indent=2),encoding="utf-8"); return res
