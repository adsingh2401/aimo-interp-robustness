"""Write submission/artifacts/priors.json: majority label per configuration.

This is the fallback prediction when a probe is missing or fails. Source: the
official train-main-v2 labels (72% robust overall; the val split is close to
balanced, so this is a safety net, not a method).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
from robust_core import config_key  # noqa: E402

df = pd.read_parquet(ROOT / "data/raw/train-main-v2.parquet")
df = df[df.is_robust.notna()]
priors = {}
for (model_id, effort), g in df.groupby(["model_id", "reasoning_effort"]):
    priors[config_key(model_id, effort)] = bool(g.is_robust.astype(bool).mean() >= 0.5)
    print(f"{config_key(model_id, effort):55s} n={len(g):3d} robust_rate={g.is_robust.astype(bool).mean():.2f}")
out = ROOT / "submission/artifacts/priors.json"
out.write_text(json.dumps(priors, indent=2) + "\n")
print(f"wrote {out}")
