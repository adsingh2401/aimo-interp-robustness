"""Simulate a test-time perturbation self-check on our samples (2026-10-16 protocol news).

Organizers: test cases exclude problems the model does not solve consistently, and the training
labels use no no_solution family. So the label is about generic-family drops on solved problems.
The test-time check: sample the model once on m variants per generic family and count how often
its answer differs from its own majority answer on the original (no reference needed).

    python analysis/selfcheck_sim.py

For each config, among consistently solved cases (base accuracy >= --min-base):
- flip rate f from m variants per family (the "probe" half), versus
- a target rebuilt from the other variants only: P(robust) under the official protocol, as in
  datagen/soft_labels.py, generic families only.
Also scores f against the 71 labelled train-main-v2 cases on our problems (official labels).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT / "analysis"))
import robust_core  # noqa: E402
from calibrate_sampler import soft_auc  # noqa: E402
from label import load_samples, reference_answers  # noqa: E402
from sample import build_prompts  # noqa: E402
from soft_labels import p_robust  # noqa: E402

GENERIC = ["rename", "rephrase", "distract", "domain", "typos"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-base", type=float, default=0.875)
    ap.add_argument("--m", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--families", nargs="+", default=GENERIC)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    refs = reference_answers()
    active = {(it["pid"], it["vid"]) for it in build_prompts(None)}
    official = pd.DataFrame(json.load(open(ROOT / "data/raw/train-main-v2.labels.json")))
    official["config"] = [robust_core.config_key(m, e) for m, e in zip(official.model_id, official.effort)]
    official = official[official.is_robust.notna()]

    print(f"cases with base accuracy >= {args.min_base}; families used for the check: {args.families}")
    ext_all = []
    for path in sorted((ROOT / "data/samples").glob("*.jsonl")):
        recs = defaultdict(lambda: defaultdict(list))  # pid -> family -> [(answers, truncated)]
        for r in load_samples(path):
            if (r["pid"], r["vid"]) in active and r["pid"] in refs:
                recs[r["pid"]][r["family"]].append((r["answers"], r["truncated"]))
        rows = []
        for pid, fams in recs.items():
            if "original" not in fams:
                continue
            ans, trunc = fams["original"][0]
            ok = [a == refs[pid] and not t for a, t in zip(ans, trunc)]
            base = sum(ok) / len(ok)
            if base < args.min_base:
                continue
            majority = Counter(a for a, t in zip(ans, trunc) if not t and a is not None).most_common(1)
            majority = majority[0][0] if majority else None
            row = dict(pid=pid, base=base)
            for m in args.m:
                flips, n, held = 0, 0, {}
                for fam in GENERIC:
                    samples = [(v[0][0], v[1][0]) for v in fams.get(fam, [])]
                    order = rng.permutation(len(samples)) if samples else []
                    probe = [samples[i] for i in order[:m]] if fam in args.families else []
                    rest = [samples[i] for i in order[m:]] if fam in args.families else samples
                    for a, t in probe:
                        flips += (t or a != majority)
                        n += 1
                    if rest:
                        held[fam] = [a == refs[pid] and not t for a, t in rest]
                row[f"flip_m{m}"] = flips / n if n else np.nan
                row[f"target_m{m}"] = p_robust(ok, held, rng) if held else np.nan
            # all variants, for the official comparison
            allv = [(v[0][0], v[1][0]) for f in args.families for v in fams.get(f, [])]
            row["flip_all"] = np.mean([t or a != majority for a, t in allv]) if allv else np.nan
            row["n_flips"] = sum(t or a != majority for a, t in allv)
            rows.append(row)
        d = pd.DataFrame(rows)
        if d.empty:
            continue
        msg = f"{path.stem:46s} n={len(d):4d}"
        for m in args.m:
            ok_rows = d[d[f"target_m{m}"].notna() & d[f"flip_m{m}"].notna()]
            msg += (f"  m={m}: target mean {ok_rows[f'target_m{m}'].mean():.2f}, "
                    f"AUC {soft_auc(-ok_rows[f'flip_m{m}'], ok_rows[f'target_m{m}']):.2f}")
        print(msg)
        off = official[official.config == path.stem].merge(d, on="pid")
        for _, o in off.iterrows():
            ext_all.append(dict(config=path.stem, official=bool(o.is_robust), flip=o.flip_all, base=o.base,
                                n_flips=o.n_flips))
    e = pd.DataFrame(ext_all)
    if len(e):
        print(f"\nofficial train-main-v2 cases that are consistently solved in our data: n={len(e)}, "
              f"robust share {e.official.mean():.2f}")
        print(f"AUC of -flip rate (all our variants) vs official label: {soft_auc(-e.flip, e.official.astype(float)):.2f}")
        for k in (1, 2):
            print(f"accuracy of 'spurious if at least {k} flip(s)': {((e.n_flips < k) == e.official).mean():.2f}")
        print(e.groupby(pd.cut(e.flip, [-0.01, 0.0, 0.05, 0.1, 0.2, 1.0])).official.agg(["count", "mean"]))


if __name__ == "__main__":
    main()
