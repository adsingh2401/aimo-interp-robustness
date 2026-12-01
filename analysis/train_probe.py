"""Train per-config hidden-state probes on the soft targets and write submission artifacts.

    python analysis/train_probe.py --target p_all          # report CV, write nothing
    python analysis/train_probe.py --target p_all --write  # also write submission/artifacts/probe/

For each config a ridge regressor maps one layer's pooled prompt representation to the soft target
(datagen/soft_labels.py); the case is predicted robust when the prediction is >= 0.5. The layer,
pooling and ridge strength are chosen by problem-grouped CV.

Metric: expected accuracy, mean(p if predicted robust else 1 - p), i.e. the expected agreement with
a label drawn by the official protocol. The baseline is the best constant prediction. Problems
that are in train-main-v2 are held out of every fit and scored against the official labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import robust_core  # noqa: E402

ALPHAS = [1e2, 1e3, 1e4]
LAYER_FRACTIONS = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
POOLS = {0: "last", 1: "mean"}


def expected_acc(pred_robust: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.where(pred_robust, p, 1 - p)))


def make_model(alpha: float, n: int):
    return make_pipeline(StandardScaler(), PCA(n_components=min(32, n - 1), random_state=0), Ridge(alpha=alpha))


def cv_predict(X: np.ndarray, y: np.ndarray, alpha: float, seeds=(0, 1, 2)) -> np.ndarray:
    """Out-of-fold predictions averaged over repeated 5-fold splits (one row per problem)."""
    out = np.zeros((len(seeds), len(y)))
    for s, seed in enumerate(seeds):
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
            out[s, te] = make_model(alpha, len(tr)).fit(X[tr], y[tr]).predict(X[te])
    return out.mean(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="p_all", choices=["p_all", "p_generic"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--min-gain", type=float, default=0.03, help="ship a probe only if CV beats the constant by this")
    args = ap.parse_args()

    soft = pd.read_csv(ROOT / "data/labels/soft_labels.csv")
    official = pd.DataFrame(json.load(open(ROOT / "data/raw/train-main-v2.labels.json")))
    official["config"] = [robust_core.config_key(m, e) for m, e in zip(official.model_id, official.effort)]
    official = official[official.is_robust.notna()]
    held_out = set(official.pid)

    summary, ext_rows = [], []
    for config, rows in soft.groupby("config"):
        z = np.load(ROOT / f"data/features/{config}.npz")
        index = {pid: i for i, pid in enumerate(z["pids"])}
        rows = rows[rows.pid.isin(index)]
        train = rows[~rows.pid.isin(held_out)]
        feats = z["feats"]
        n_layers = feats.shape[1]
        y = train[args.target].to_numpy()
        const = max(y.mean(), 1 - y.mean())
        best = None
        for frac in LAYER_FRACTIONS:
            layer = min(n_layers - 1, round(frac * (n_layers - 1)))
            for pool in POOLS:
                X = feats[[index[p] for p in train.pid], layer, pool].astype(np.float32)
                for alpha in ALPHAS:
                    acc = expected_acc(cv_predict(X, y, alpha) >= 0.5, y)
                    if best is None or acc > best[0]:
                        best = (acc, layer, pool, alpha)
        acc, layer, pool, alpha = best
        # Refit on all training problems; score the held-out official cases.
        X = feats[[index[p] for p in train.pid], layer, pool].astype(np.float32)
        model = make_model(alpha, len(y)).fit(X, y)
        off = official[(official.config == config) & official.pid.isin(index)]
        if len(off):
            Xo = feats[[index[p] for p in off.pid], layer, pool].astype(np.float32)
            pred = model.predict(Xo) >= 0.5
            for p_, o, r in zip(pred, off.is_robust.astype(bool), off.pid):
                ext_rows.append(dict(config=config, pid=r, pred=bool(p_), official=bool(o), const=bool(y.mean() >= 0.5)))
        ship = acc - const >= args.min_gain
        summary.append(dict(config=config, n=len(y), target_mean=round(y.mean(), 2), const=round(const, 3),
                            cv=round(acc, 3), gain=round(acc - const, 3), layer=layer, pool=POOLS[pool],
                            alpha=alpha, ship=ship))
        if args.write and ship:
            import joblib
            out = ROOT / "submission/artifacts/probe" / f"{config}.joblib"
            out.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(dict(layers=[layer], pool=pool, pipeline=model, threshold=0.5, target=args.target,
                             cv_expected_acc=acc), out)
        print(summary[-1], flush=True)

    print(pd.DataFrame(summary).to_string(index=False))
    ext = pd.DataFrame(ext_rows)
    if len(ext):
        print(f"\nofficial train-main-v2 cases (held out of every fit): n={len(ext)}  "
              f"probe acc={np.mean(ext.pred == ext.official):.2f}  constant acc={np.mean(ext.const == ext.official):.2f}  "
              f"always-robust acc={ext.official.mean():.2f}")


if __name__ == "__main__":
    main()
