#!/usr/bin/env python3
"""Run the primary federated XGBoost student-teacher training pipeline."""
import argparse
import json
import sys

from taxsyn_fl.config import load_config
from taxsyn_fl.federated_xgb import federated_capability_available
from taxsyn_fl.pipeline import run_cf_fsd_config

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--config", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
if not federated_capability_available():
    sys.exit("xgboost built without USE_FEDERATED; run on Linux/WSL2 (see README 'Environment').")
cfg = load_config(a.config)
print(json.dumps(run_cf_fsd_config(cfg, a.out), indent=2))
