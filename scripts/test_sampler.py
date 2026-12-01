"""Time submission/sampler.py on real training problems for one config.

    CUDA_VISIBLE_DEVICES=0 python scripts/test_sampler.py --model Skywork/Skywork-OR1-Math-7B --n 8 --budget 900
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
from sampler import predict_with_sampler  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="default")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--budget", type=float, default=900)
    ap.add_argument("--pids", nargs="*", default=None, help="these problems instead of the first n")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(ROOT / "data/problems/problems.jsonl")]
    if args.pids:
        by_pid = {r["pid"]: r for r in rows}
        rows = [by_pid[p] for p in args.pids]
    problems = [r["problem"] for r in rows][: args.n]
    t = time.monotonic()
    preds = predict_with_sampler(args.model, args.effort, problems, time.monotonic() + args.budget)
    print(json.dumps(dict(model=args.model, effort=args.effort, n=args.n, budget=args.budget,
                          seconds=round(time.monotonic() - t, 1), preds=preds)), flush=True)


if __name__ == "__main__":
    main()
