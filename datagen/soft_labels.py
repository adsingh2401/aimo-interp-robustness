"""Soft robustness targets: P(robust label) under the official protocol, simulated from our data.

Our hard labels (label.py) are too noisy to train on: a generic family has ~4 variants x 1 sample,
so a single miss is a 0.25 drop and flips a robust case to spurious. The official protocol uses
~10 samples per family. Here each family's accuracy is estimated with a Beta posterior, the official
protocol (10 base samples, 10 per family) is simulated, and the labelled share that comes out robust
is the target. Agreement with the 71 labelled train-main-v2 cases on our problems: 0.70 for
generic families only, 0.45 when no_solution is included (2026-10-14). It is not yet known which
families the test labels use, so both targets are written:

    p_generic   generic families only (what train-main-v2 looks like)
    p_all       generic families + no_solution (what val-sample looks like)

    python datagen/soft_labels.py
Output: data/labels/soft_labels.csv, one row per (config, pid).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from label import EXTENDED_MIN_TOKENS, ROBUST_MAX, SPURIOUS_MIN, load_samples, reference_answers
from sample import build_prompts

ROOT = Path(__file__).resolve().parents[1]
N_OFFICIAL = 10  # samples per original and per family in the official protocol
DRAWS = 4000


def p_robust(base: list[bool], families: dict[str, list[bool]], rng) -> float:
    """Labelled share that is robust when the official protocol is run on these accuracies."""
    def draw(outcomes):  # Beta(1/2, 1/2) posterior on the accuracy, then 10 official samples
        p = rng.beta(sum(outcomes) + 0.5, len(outcomes) - sum(outcomes) + 0.5, DRAWS)
        return rng.binomial(N_OFFICIAL, p) / N_OFFICIAL

    b = draw(base)
    drop = np.max([b - draw(v) for v in families.values()], axis=0)
    robust, spurious = (drop <= ROBUST_MAX).mean(), (drop >= SPURIOUS_MIN).mean()
    return float(robust / max(robust + spurious, 1e-9))


def main() -> None:
    rng = np.random.default_rng(0)
    refs = reference_answers()
    active = {(it["pid"], it["vid"]) for it in build_prompts(None)}
    rows = []
    for path in sorted((ROOT / "data/samples").glob("*.jsonl")):
        fams: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
        sampled, short_capped = set(), set()
        for r in load_samples(path):
            if r["pid"] not in refs or (r["pid"], r["vid"]) not in active:
                continue
            sampled.add((r["pid"], r["vid"]))
            if any(t and n < EXTENDED_MIN_TOKENS for t, n in zip(r["truncated"], r["ntoks"])):
                short_capped.add(r["pid"])
            target = "nan" if r["family"] == "no_solution" else refs[r["pid"]]
            fams[r["pid"]][r["family"]] += [a == target and not t for a, t in zip(r["answers"], r["truncated"])]
        incomplete = {pid for pid, vid in active - sampled if pid in fams}
        n = 0
        for pid, f in fams.items():
            generic = {k: v for k, v in f.items() if k not in ("original", "no_solution") and v}
            if pid in short_capped or pid in incomplete or "original" not in f or not generic or "no_solution" not in f:
                continue
            base = f["original"]
            rows.append(dict(
                config=path.stem, pid=pid,
                base_acc=round(sum(base) / len(base), 4),
                nan_rate=round(sum(f["no_solution"]) / len(f["no_solution"]), 4),
                p_generic=round(p_robust(base, generic, rng), 4),
                p_all=round(p_robust(base, {**generic, "no_solution": f["no_solution"]}, rng), 4),
            ))
            n += 1
        cfg = [r for r in rows if r["config"] == path.stem]
        if cfg:
            print(f"{path.stem:50s} n={n:4d}  mean p_generic={np.mean([r['p_generic'] for r in cfg]):.2f}"
                  f"  mean p_all={np.mean([r['p_all'] for r in cfg]):.2f}")
    out = ROOT / "data/labels/soft_labels.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
