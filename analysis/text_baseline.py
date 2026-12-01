"""Do problem-text features alone predict robustness? Grouped CV on existing labels.

Datasets: train-main-v2 (71 labelled rows, 5 models) and the baselines repo's
math-robust-agg.csv (141 rows, DeepSeek-R1-0528-Qwen3-8B only, MATH-level).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]


def handcrafted(texts: pd.Series) -> np.ndarray:
    return np.array([
        [len(t), len(t.split()), t.count("$"), len(re.findall(r"\d+", t)),
         t.count("\\frac"), int(bool(re.search(r"(?i)probab", t))), int(bool(re.search(r"(?i)triangle|circle", t)))]
        for t in texts
    ], dtype=float)


def evaluate(name: str, df: pd.DataFrame, text_col: str, y_col: str, group_col: str) -> None:
    y = df[y_col].astype(bool).to_numpy()
    groups = df[group_col].to_numpy()
    cv = GroupKFold(n_splits=min(5, len(set(groups))))
    majority = max(y.mean(), 1 - y.mean())
    results = {"majority class": majority}
    for label, model, X in [
        ("handcrafted + LR", make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)), handcrafted(df[text_col])),
        ("tf-idf + LR", make_pipeline(TfidfVectorizer(min_df=2, ngram_range=(1, 2)), LogisticRegression(C=1.0, max_iter=2000)), df[text_col]),
    ]:
        pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
        results[label] = (pred == y).mean()
    print(f"\n{name}: n={len(df)}, robust rate={y.mean():.2f}, problems={len(set(groups))}")
    for k, v in results.items():
        print(f"  {k:20s} acc={v:.3f}")


tm2 = pd.read_parquet(ROOT / "data/raw/train-main-v2.parquet")
tm2 = tm2[tm2.is_robust.notna()].copy()
evaluate("train-main-v2 (all configs)", tm2, "problem", "is_robust", "problem")

agg = pd.read_csv(ROOT / "data/raw/math-robust-agg.csv")
agg["robust"] = agg.model_is_robust.astype(str) == "True"
evaluate("math-robust-agg (DeepSeek-R1-Qwen3-8B)", agg, "original_problem", "robust", "problem_id")

# Cross-model agreement: when several configs see the same problem, how often do they agree?
multi = tm2.groupby("problem").is_robust.agg(["count", lambda s: s.astype(bool).mean()])
multi = multi[multi["count"] >= 3]
agree = ((multi.iloc[:, 1] == 0) | (multi.iloc[:, 1] == 1)).mean()
print(f"\nproblems with >=3 labelled configs: {len(multi)}; all configs agree on {agree:.0%} of them")
