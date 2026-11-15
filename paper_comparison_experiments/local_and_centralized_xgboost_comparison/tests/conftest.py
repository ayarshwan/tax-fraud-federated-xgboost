from __future__ import annotations

import sys
from pathlib import Path


FL_ROOT = Path(__file__).resolve().parents[2]
for path in (
    FL_ROOT / "src",
    FL_ROOT / "phase_b2_direct_fedxgb",
    FL_ROOT / "phase_b3_local_centralized_xgb",
):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)
