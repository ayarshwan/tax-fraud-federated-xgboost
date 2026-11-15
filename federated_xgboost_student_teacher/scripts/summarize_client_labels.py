#!/usr/bin/env python3
import argparse, pandas as pd
from taxsyn_fl.data import load_panel, prospective_masks, operational_audit_mask
from taxsyn_fl.clients import assign_clients
p=argparse.ArgumentParser(); p.add_argument("tables"); p.add_argument("--topology",default="office25_hash"); a=p.parse_args()
df=load_panel(a.tables); tr=df.loc[prospective_masks(df)["train"]].copy(); tr["client_id"]=assign_clients(tr,a.topology); aud=tr.loc[operational_audit_mask(tr)]
print(aud.groupby("client_id",observed=True).agg(audits=("audit_selected","size"),strong_positive=("observed_positive_gap","sum"),issues=("observed_issue","sum")).sort_index().to_string())
