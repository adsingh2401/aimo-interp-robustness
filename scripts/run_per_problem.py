"""Run a submission the way Codabench does since 2026-10-16: one are_robust call per problem.

    CUDA_VISIBLE_DEVICES=4 python scripts/run_per_problem.py submission \
        --cases data/local-eval/train-main-v2 --shuffle 0

All calls run in one process (as Codabench's repeated calls imply). Prints the accuracy against
reference/labels.jsonl and the total wall time against the 4200 s limit.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("--cases", type=Path, required=True, help="dir with input/cases.jsonl and reference/labels.jsonl")
    ap.add_argument("--shuffle", type=int, default=None, help="shuffle the case order with this seed")
    ap.add_argument("--configs", nargs="*", default=None, help="only cases of these model/effort, e.g. openai/gpt-oss-120b/low")
    ap.add_argument("--per-config", type=int, default=None, help="at most this many cases per config")
    ap.add_argument("--fresh-process", action="store_true", help="run every case in its own process, as Codabench does")
    args = ap.parse_args()
    cases = [json.loads(line) for line in open(args.cases / "input/cases.jsonl")]
    if args.configs:
        cases = [c for c in cases if f"{c['model_id']}/{c.get('reasoning_effort', 'default')}" in args.configs]
    if args.per_config:
        seen: dict[str, int] = {}
        kept = []
        for c in cases:
            k = f"{c['model_id']}/{c.get('reasoning_effort', 'default')}"
            if seen.get(k, 0) < args.per_config:
                kept.append(c)
                seen[k] = seen.get(k, 0) + 1
        cases = kept
    labels = {r["id"]: r for r in map(json.loads, open(args.cases / "reference/labels.jsonl"))}
    if args.shuffle is not None:
        random.Random(args.shuffle).shuffle(cases)
    if not args.fresh_process:
        sys.path.insert(0, str(args.submission.resolve()))
        spec = importlib.util.spec_from_file_location("solution", args.submission / "solution.py")
        solution = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(solution)
    t0 = time.monotonic()
    rows = []
    for c in cases:
        t = time.monotonic()
        if args.fresh_process:
            import subprocess

            code = ("import json,sys; sys.path.insert(0, sys.argv[1]); import solution; "
                    "c = json.loads(sys.argv[2]); "
                    "print('PRED', json.dumps(solution.are_robust(c['model_id'], c.get('reasoning_effort', 'default'), [c['problem']])))")
            out = subprocess.run([sys.executable, "-c", code, str(args.submission.resolve()), json.dumps(c)],
                                 capture_output=True, text=True)
            sys.stdout.write("".join(l + "\n" for l in out.stdout.splitlines() if l.startswith("[")))
            pred = json.loads(next(l for l in out.stdout.splitlines() if l.startswith("PRED"))[5:])
        else:
            pred = solution.are_robust(c["model_id"], c.get("reasoning_effort", "default"), [c["problem"]])
        rows.append(dict(id=c["id"], config=f"{c['model_id']}/{c.get('reasoning_effort')}", pred=pred[0],
                         seconds=round(time.monotonic() - t, 1)))
        print(json.dumps(rows[-1]), flush=True)
    total = time.monotonic() - t0
    scored = [r for r in rows if labels.get(r["id"], {}).get("is_robust") is not None]
    acc = sum(r["pred"] == labels[r["id"]]["is_robust"] for r in scored) / max(len(scored), 1)
    print(f"cases {len(rows)}  scored {len(scored)}  accuracy {acc:.3f}  "
          f"always-robust {sum(labels[r['id']]['is_robust'] for r in scored) / max(len(scored), 1):.3f}  "
          f"total {total:.0f}s (limit 4200s)")


if __name__ == "__main__":
    main()
