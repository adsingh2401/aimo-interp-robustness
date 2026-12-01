"""Problem-level check of early divergence (analysis/early_divergence.py): per consistently solved
problem, the lowest prefix word overlap over its generic variants, against
(a) whether any of those variants actually flipped (our data), and
(b) the official train-main-v2 label where one exists.

    python analysis/early_divergence_problem.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "submission"))
import robust_core  # noqa: E402
from calibrate_sampler import soft_auc  # noqa: E402
from early_divergence import CONFIGS, GENERIC, jaccard, load_traces, trigrams  # noqa: E402
from label import load_samples, reference_answers  # noqa: E402
from sample import build_prompts  # noqa: E402

TOKENS = {"Qwen__Qwen3.5-4B@default": 1024}
DEFAULT_TOKENS = 4096


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=sorted(GENERIC))
    ap.add_argument("--k-orig", type=int, default=8, help="original samples compared against (test time: 2)")
    ap.add_argument("--tokens", type=int, default=None, help="prefix tokens for every config")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--dump", type=Path, default=None, help="write per-config score quantiles (JSON)")
    args = ap.parse_args()
    families = set(args.families)
    refs = reference_answers()
    active = {(it["pid"], it["vid"]) for it in build_prompts(None)}
    official = json.load(open(ROOT / "data/raw/train-main-v2.labels.json"))
    off = {(robust_core.config_key(o["model_id"], o["effort"]), o["pid"]): o["is_robust"]
           for o in official if o["is_robust"] is not None}
    pooled_x, pooled_y = [], []
    dump = {}
    for cfg in args.configs or CONFIGS:
        n_tok = args.tokens or TOKENS.get(cfg, DEFAULT_TOKENS)
        traces = load_traces(cfg)
        by_pid = defaultdict(list)
        for r in load_samples(ROOT / f"data/samples/{cfg}.jsonl"):
            if (r["pid"], r["vid"]) in active:
                by_pid[r["pid"]].append(r)
        xs, any_flip, ox, oy = [], [], [], []
        for pid, rs in by_pid.items():
            orig = next((r for r in rs if r["family"] == "original"), None)
            if orig is None or pid not in refs or (pid, "o") not in traces:
                continue
            if np.mean([a == refs[pid] and not t for a, t in zip(orig["answers"], orig["truncated"])]) < 0.875:
                continue
            majority = Counter(a for a, t in zip(orig["answers"], orig["truncated"]) if not t and a).most_common(1)[0][0]
            otri = [trigrams(o[: 4 * n_tok]) for o in traces[(pid, "o")][: args.k_orig]]
            overlaps, flips = [], []
            for r in rs:
                if r["family"] in families and (pid, r["vid"]) in traces:
                    vt = trigrams(traces[(pid, r["vid"])][0][: 4 * n_tok])
                    overlaps.append(max(jaccard(vt, o) for o in otri))
                    flips.append(r["truncated"][0] or r["answers"][0] != majority)
            if not overlaps:
                continue
            xs.append(min(overlaps))
            any_flip.append(float(any(flips)))
            if (cfg, pid) in off:
                ox.append(min(overlaps))
                oy.append(float(off[(cfg, pid)]))
        xs, any_flip = np.array(xs), np.array(any_flip)
        dump[cfg] = dict(n=len(xs), q10=float(np.quantile(xs, 0.10)), q25=float(np.quantile(xs, 0.25)),
                         q50=float(np.quantile(xs, 0.50)), tokens=n_tok, k_orig=args.k_orig,
                         families=sorted(families))
        msg = (f"{cfg:46s} {n_tok:5d} tokens: {len(xs):3d} solved problems, {any_flip.mean():.2f} with a flip; "
               f"AUC(low overlap -> flip) {soft_auc(-xs, any_flip):.2f}")
        if len(oy) >= 3:
            # z-score within config so configs can be pooled for the official check
            z = (np.array(ox) - xs.mean()) / (xs.std() + 1e-9)
            pooled_x += list(z)
            pooled_y += oy
            msg += f"; official cases {len(oy)} ({np.mean(oy):.2f} robust)"
        print(msg)
    if args.dump:
        args.dump.write_text(json.dumps(dump, indent=2) + "\n")
        print(f"wrote {args.dump}")
    if pooled_y:
        print(f"\npooled official cases: {len(pooled_y)}, robust share {np.mean(pooled_y):.2f}, "
              f"AUC(high overlap -> robust) {soft_auc(np.array(pooled_x), np.array(pooled_y)):.2f}")


if __name__ == "__main__":
    main()
