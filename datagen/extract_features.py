"""Extract hidden-state features for every labelled (config, problem) pair.

Uses submission/probe.py's `encode_problems` with plain transformers, the same
code path as the eval container, so the trained probe sees identical features.

    CUDA_VISIBLE_DEVICES=0 python datagen/extract_features.py --model Qwen/Qwen3.5-4B
    CUDA_VISIBLE_DEVICES=3 python datagen/extract_features.py --model openai/gpt-oss-120b --effort low

Output: data/features/<config_key>.npz with pids [n] and feats [n, layers+1, 2, hidden] (float16).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import robust_core  # noqa: E402
from probe import encode_problems, load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(robust_core.MODELS))
    ap.add_argument("--effort", default="default", choices=["default", "low", "medium", "high"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    key = robust_core.config_key(args.model, args.effort)
    problems = [json.loads(l) for l in open(ROOT / "data/problems/problems.jsonl")][: args.limit]
    model, tokenizer = load_model(args.model)

    t0 = time.time()
    feats = []
    for i, p in enumerate(problems):
        feats.append(encode_problems(model, tokenizer, args.model, args.effort, [p["problem"]])[0].astype(np.float16))
        if i % 100 == 0:
            print(f"[{key}] {i}/{len(problems)} {(time.time() - t0) / (i + 1):.3f}s/problem")
    out = ROOT / f"data/features/{key}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, pids=np.array([p["pid"] for p in problems]), feats=np.stack(feats))
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
