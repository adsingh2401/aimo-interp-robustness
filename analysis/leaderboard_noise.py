"""How much of the public leaderboard is noise? Aggregate statistics only (no team names).

    curl -s 'https://www.codabench.org/api/phases/30038/get_leaderboard/?page_size=500&page=N' (N=1..4)
    python analysis/leaderboard_noise.py lb_p1.json lb_p2.json lb_p3.json lb_p4.json
    python analysis/leaderboard_noise.py      # the anonymized snapshot, data/leaderboard/snapshot.json

For each (team, track): the number of scored submissions and the best accuracy. Compared with the
expected best-of-k score of a predictor that is right on each case with probability 0.5, on 21 (Main)
or 14 (Small) cases. A submission scored more than once on the same track shows run-to-run spread.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

TRACKS = {36237: ("Main", 21), 36241: ("Small", 14)}


def best_of_k(n: int, k: int) -> float:
    """E[max of k independent Binomial(n, 0.5)] / n."""
    cdf = binom.cdf(np.arange(n + 1), n, 0.5)
    pmf_max = np.diff(np.concatenate([[0.0], cdf ** k]))
    return float((np.arange(n + 1) * pmf_max).sum() / n)


def main() -> None:
    paths = sys.argv[1:] or [Path(__file__).resolve().parents[1] / "data/leaderboard/snapshot.json"]
    subs = [s for path in paths for s in json.load(open(path))["submissions"]]
    for s in subs:
        s.setdefault("owner", s.get("team"))
    print(f"{len(subs)} submissions, {len({s['owner'] for s in subs})} teams")
    per = collections.defaultdict(list)  # (owner, task) -> best per submission
    spreads = {t: [] for t in TRACKS}
    for s in subs:
        acc = collections.defaultdict(list)
        for sc in s["scores"]:
            if sc["column_key"] == "accuracy" and sc["task_id"] in TRACKS:
                acc[sc["task_id"]].append(float(sc["score"]))
        for t, v in acc.items():
            per[(s["owner"], t)].append(max(v))
            if len(v) > 1:
                spreads[t].append(max(v) - min(v))
    for t, (name, n) in TRACKS.items():
        rows = [(len(v), max(v)) for (o, tt), v in per.items() if tt == t]
        print(f"\n{name} ({n} cases): {len(rows)} teams, {sum(k for k, _ in rows)} scored submissions")
        for lo, hi in [(1, 1), (2, 4), (5, 9), (10, 19), (20, 10**9)]:
            b = [m for k, m in rows if lo <= k <= hi]
            if b:
                print(f"  {lo:>2}-{hi if hi < 10**9 else '':<3} submissions: {len(b):3d} teams, median best "
                      f"{np.median(b):.2f}; coin-flip best-of-{lo}: {best_of_k(n, lo):.2f}")
        sp = np.array(spreads[t])
        if len(sp):
            print(f"  scored more than once: {len(sp)} submissions; spread > 0 in {(sp > 0).sum()}, "
                  f"median nonzero spread {np.median(sp[sp > 0]) if (sp > 0).any() else 0:.2f}, max {sp.max():.2f}")


if __name__ == "__main__":
    main()
