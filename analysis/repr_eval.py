"""Evaluate representation stability (analysis/repr_stability.py) as a robustness signal.

    python analysis/repr_eval.py

Score = cosine distance between the original's and the variants' hidden states (larger means less
stable, predicted spurious). Per config, the layer, pooling (last token or mean) and aggregation
(mean or max over the 8 variants) are chosen on our own target: p_generic on consistently solved
problems (data/labels/soft_labels.csv, base accuracy >= 0.875). The chosen feature is then scored
on the official train-main-v2 labels, which played no part in the choice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "submission"))
import robust_core  # noqa: E402
from calibrate_sampler import soft_auc  # noqa: E402

FRACTIONS = [0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]


def main() -> None:
    soft = pd.read_csv(ROOT / "data/labels/soft_labels.csv")
    official = pd.DataFrame(json.load(open(ROOT / "data/raw/train-main-v2.labels.json")))
    official["config"] = [robust_core.config_key(m, e) for m, e in zip(official.model_id, official.effort)]
    official = official[official.is_robust.notna()]
    pooled = []
    for path in sorted((ROOT / "data/repr").glob("*.npz")):
        cfg = path.stem
        z = np.load(path)
        idx = {p: i for i, p in enumerate(z["pids"])}
        dist = z["dist"]  # [n, 8, layers+1, 2]
        n_layers = dist.shape[2]
        s = soft[(soft.config == cfg) & (soft.base_acc >= 0.875) & soft.pid.isin(idx)]
        best = None
        for frac in FRACTIONS:
            layer = round(frac * (n_layers - 1))
            for pool in (0, 1):
                for agg in ("mean", "max"):
                    f = getattr(dist[:, :, layer, pool], agg)(axis=1)
                    x = np.array([f[idx[p]] for p in s.pid])
                    auc = soft_auc(-x, s.p_generic.to_numpy())
                    if best is None or auc > best[0]:
                        best = (auc, layer, pool, agg, f)
        auc, layer, pool, agg, f = best
        off = official[(official.config == cfg) & official.pid.isin(idx)]
        msg = (f"{cfg:46s} solved={len(s):3d}  best on our data: layer {layer} {'last' if pool == 0 else 'mean'} "
               f"{agg}, AUC {auc:.2f}")
        if len(off):
            xo = np.array([f[idx[p]] for p in off.pid])
            yo = off.is_robust.astype(float).to_numpy()
            if 0 < yo.mean() < 1:
                msg += f" | official n={len(off)} AUC {soft_auc(-xo, yo):.2f}"
            mu, sd = f[[idx[p] for p in s.pid]].mean(), f[[idx[p] for p in s.pid]].std() + 1e-9
            pooled += [((x - mu) / sd, y) for x, y in zip(xo, yo)]
        print(msg, flush=True)
    if pooled:
        x, y = np.array([p[0] for p in pooled]), np.array([p[1] for p in pooled])
        print(f"\npooled official cases: n={len(y)}, robust share {y.mean():.2f}, AUC {soft_auc(-x, y):.2f}")


if __name__ == "__main__":
    main()
