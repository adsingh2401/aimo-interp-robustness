"""Predict the soft target from cheap test-time samples (datagen/testtime_features.py).

    python analysis/train_testtime.py --target p_all

Per problem, the k capped samples become a small feature vector: majority-answer share, number of
distinct answers, NaN share, forced / truncated share, mean and tail log-prob, and reasoning-marker
rates. A ridge model per config is scored like analysis/train_probe.py (expected accuracy against
the soft target, problem-grouped CV, train-main-v2 problems held out and scored on official labels).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import robust_core  # noqa: E402

MARKERS = ["m_wait", "m_but", "m_alternatively", "m_hmm", "m_verify", "m_impossible", "m_nan"]
ALPHAS = [0.3, 3, 30]


def sample_features(samples: list[dict]) -> list[float]:
    answers = [s["answer"] for s in samples]
    counts = Counter(a for a in answers if a is not None)
    k = len(samples)
    ntoks = np.array([s["ntoks"] for s in samples], float)
    return [
        counts.most_common(1)[0][1] / k if counts else 0.0,  # majority share
        len(counts) / k,  # distinct answers
        sum(a is None for a in answers) / k,
        sum(a == "nan" for a in answers) / k,
        np.mean([s["forced"] for s in samples]),
        np.mean([s["truncated"] for s in samples]),
        np.nanmean([s["mean_lp"] for s in samples]),
        np.nanmean([s["tail_lp"] for s in samples]),
        np.log1p(ntoks.mean()),
        *[np.mean([s[m] for s in samples]) / max(ntoks.mean() / 1000, 1e-3) for m in MARKERS],
    ]


def expected_acc(pred_robust, p) -> float:
    return float(np.mean(np.where(pred_robust, p, 1 - p)))


def cv_predict(X, y, alpha, seeds=(0, 1, 2)):
    out = np.zeros((len(seeds), len(y)))
    for s, seed in enumerate(seeds):
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
            out[s, te] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X[tr], y[tr]).predict(X[te])
    return out.mean(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="p_all", choices=["p_all", "p_generic"])
    args = ap.parse_args()
    soft = pd.read_csv(ROOT / "data/labels/soft_labels.csv")
    official = pd.DataFrame(json.load(open(ROOT / "data/raw/train-main-v2.labels.json")))
    official["config"] = [robust_core.config_key(m, e) for m, e in zip(official.model_id, official.effort)]
    official = official[official.is_robust.notna()]
    held_out = set(official.pid)

    summary, ext = [], []
    for config, rows in soft.groupby("config"):
        by_pid = defaultdict(list)
        for line in open(ROOT / f"data/testtime/{config}.jsonl"):
            r = json.loads(line)
            by_pid[r["pid"]].append(r)
        feats = {pid: sample_features(s) for pid, s in by_pid.items()}
        rows = rows[rows.pid.isin(feats)]
        train = rows[~rows.pid.isin(held_out)]
        X = np.nan_to_num(np.array([feats[p] for p in train.pid]))
        y = train[args.target].to_numpy()
        const = max(y.mean(), 1 - y.mean())
        acc, alpha = max((expected_acc(cv_predict(X, y, a) >= 0.5, y), a) for a in ALPHAS)
        maj = expected_acc(X[:, 0] >= 0, y)  # placeholder so the column order is documented
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X, y)
        off = official[(official.config == config) & official.pid.isin(feats)]
        for pid, o in zip(off.pid, off.is_robust.astype(bool)):
            pred = model.predict(np.nan_to_num(np.array([feats[pid]])))[0] >= 0.5
            ext.append(dict(pred=pred, official=o, const=y.mean() >= 0.5))
        summary.append(dict(config=config, n=len(y), target_mean=round(y.mean(), 2), const=round(const, 3),
                            cv=round(acc, 3), gain=round(acc - const, 3), alpha=alpha))
        del maj
    print(pd.DataFrame(summary).to_string(index=False))
    e = pd.DataFrame(ext)
    print(f"\nofficial train-main-v2 cases held out: n={len(e)}  testtime acc={np.mean(e.pred == e.official):.2f}  "
          f"constant acc={np.mean(e.const == e.official):.2f}  always-robust acc={e.official.mean():.2f}")


if __name__ == "__main__":
    main()
