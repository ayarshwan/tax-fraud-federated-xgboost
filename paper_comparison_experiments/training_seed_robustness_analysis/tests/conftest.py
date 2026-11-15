"""Import-path setup for the additive Phase B3.5 test suite."""

from __future__ import annotations

import sys
from pathlib import Path


FL_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src",
    "phase_b2_direct_fedxgb",
    "phase_b3_local_centralized_xgb",
    "phase_b35_multiseed_xgb",
):
    path = str(FL_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)
