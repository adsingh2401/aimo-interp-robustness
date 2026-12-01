"""Compare our labels with the official train-main-v2 labels on the shared problems.

    python analysis/compare_official.py

Needs data/raw/train-main-v2.labels.json (official rows matched to our pids) and our samples. Prints:
- agreement of our hard labels (data/labels/labels.csv) with the official ones (report: 44%);
- agreement of a simulated official protocol (10 samples per family, binomial draws), using generic
  families only (report: 70%) and including the no-solution family (report: 47%);
- for each agreement, the share of the majority official label and Cohen's kappa;
- the same four labellings (hard or simulated, with or without the no-solution family) on the common
  set of cases where all four are defined, so the effects of smoothing and of the family separate;
- the correlation between our NaN-detection gap (base accuracy minus NaN rate) and the official max_drop
  (report: -0.05), with n and a 95% Fisher-z interval.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "submission"))
import robust_core  # noqa: E402
from label import load_samples, reference_answers  # noqa: E402
from sample import build_prompts  # noqa: E402


def p_robust(base: float, families: dict[str, float], ns: float | None, rng, draws: int = 4000) -> tuple[float, float]:
    """P(robust | labelled) under 10 samples per family, generic only and with the no-solution family."""
    b = rng.binomial(10, base, draws) / 10
    drop = np.max([b - rng.binomial(10, p, draws) / 10 for p in families.values()], axis=0)
    out = []
    for d in (drop, None if ns is None else np.maximum(drop, b - rng.binomial(10, ns, draws) / 10)):
        if d is None:
            out.append(np.nan)
            continue
        rob, spu = (d <= 0.10).mean(), (d >= 0.25).mean()
        out.append(rob / max(rob + spu, 1e-9))
    return out[0], out[1]


def agreement(pred, official) -> str:
    """Agreement, majority-label share and Cohen's kappa for two boolean label vectors."""
    pred, official = np.asarray(pred, bool), np.asarray(official, bool)
    agree = (pred == official).mean()
    majority = max(official.mean(), 1 - official.mean())
    chance = pred.mean() * official.mean() + (1 - pred.mean()) * (1 - official.mean())
    kappa = (agree - chance) / (1 - chance)
    return f"n={len(pred)}, agreement {agree:.2f}, majority label {majority:.2f}, kappa {kappa:.2f}"


def hard(base: float, families: dict[str, float]) -> bool | None:
    """Official rule on our measured accuracies: robust iff max_drop <= 0.10, spurious iff >= 0.25."""
    drop = max(base - p for p in families.values())
    return True if drop <= 0.10 else False if drop >= 0.25 else None


def main() -> None:
    rng = np.random.default_rng(0)
    refs = reference_answers()
    active = {(it["pid"], it["vid"]) for it in build_prompts(None)}
    off = pd.DataFrame(json.load(open(ROOT / "data/raw/train-main-v2.labels.json")))
    off["config"] = [robust_core.config_key(m, e) for m, e in zip(off.model_id, off.effort)]

    ours = pd.read_csv(ROOT / "data/labels/labels.csv")
    m = off.merge(ours, on=["config", "pid"], how="left", suffixes=("_off", "_ours"))
    both = m[m.is_robust_off.notna() & m.is_robust_ours.notna() & (m.is_robust_ours.astype(str) != "")]
    print(f"official rows {len(off)}, with a label {off.is_robust.notna().sum()}")
    print(f"hard labels: {agreement(both.is_robust_ours.astype(str) == 'True', both.is_robust_off.astype(bool))}")

    rows = []
    for config, g in off.groupby("config"):
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in load_samples(ROOT / f"data/samples/{config}.jsonl"):
            if (r["pid"], r["vid"]) in active and r["pid"] in refs:
                target = "nan" if r["family"] == "no_solution" else refs[r["pid"]]
                acc[r["pid"]][r["family"]] += [a == target and not t for a, t in zip(r["answers"], r["truncated"])]
        for _, o in g.iterrows():
            f = acc.get(o.pid)
            if not f or "original" not in f:
                continue
            base = float(np.mean(f["original"]))
            generic = {k: float(np.mean(v)) for k, v in f.items() if k not in ("original", "no_solution")}
            ns = float(np.mean(f["no_solution"])) if "no_solution" in f else None
            p_gen, p_all = p_robust(base, generic, ns, rng)
            rows.append(dict(official=o.is_robust, drop=o.max_drop, base=base, ns=ns, p_gen=p_gen, p_all=p_all,
                             hard_gen=hard(base, generic),
                             hard_all=None if ns is None else hard(base, generic | {"no_solution": ns})))
    d = pd.DataFrame(rows)
    lab = d[d.official.notna()]
    y = lab.official.astype(bool)
    print(f"simulated official protocol, {len(lab)} labelled cases:")
    print(f"  generic families only: {agreement(lab.p_gen >= 0.5, y)}")
    with_ns = lab[lab.p_all.notna()]
    print(f"  with the no-solution family: {agreement(with_ns.p_all >= 0.5, with_ns.official.astype(bool))}")
    common = lab[lab.p_all.notna() & lab.hard_gen.notna() & lab.hard_all.notna()]
    yc = common.official.astype(bool)
    print(f"common cases (all four labellings defined; probabilities thresholded at 0.5): n={len(common)}")
    print(f"  hard, generic families:        {agreement(common.hard_gen.astype(bool), yc)}")
    print(f"  hard, with no-solution:        {agreement(common.hard_all.astype(bool), yc)}")
    print(f"  simulated, generic families:   {agreement(common.p_gen >= 0.5, yc)}")
    print(f"  simulated, with no-solution:   {agreement(common.p_all >= 0.5, yc)}")
    print(f"  undefined hard labels (drop between 0.10 and 0.25): generic {lab.hard_gen.isna().sum()}, "
          f"with no-solution {lab.hard_all.isna().sum() - lab.ns.isna().sum()}; no no-solution variant {lab.ns.isna().sum()}")
    has_ns = d[d.ns.notna() & d["drop"].notna()]
    r = np.corrcoef(has_ns["drop"], has_ns["base"] - has_ns["ns"])[0, 1]
    half = 1.96 / np.sqrt(len(has_ns) - 3)
    lo, hi = np.tanh(np.arctanh(r) - half), np.tanh(np.arctanh(r) + half)
    print(f"corr(official max_drop, base - NaN rate) = {r:.2f}, n={len(has_ns)}, 95% CI [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
