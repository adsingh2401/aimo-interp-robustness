"""White-box signal: does the model's representation of a problem move under answer-preserving
perturbations? (2026-10-31, for the White-Box Award)

    CUDA_VISIBLE_DEVICES=4 python analysis/repr_stability.py --model Skywork/Skywork-OR1-Math-7B --limit 100

For each problem, one forward pass on the formatted prompt of the original and of its 8 test-time
variants (submission/variants.py: 4 typos, 4 renames). We save the cosine distance between the
original's hidden state and each variant's, at every layer, for the last prompt token and for the
mean over prompt tokens. Output: data/repr/<config>.npz with pids and dist [n, 8, layers+1, 2].
Uses submission/probe.py's model loading, so features match test time exactly.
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
from probe import load_model  # noqa: E402
from variants import self_check_variants  # noqa: E402


def representations(model, tok, model_id: str, effort: str, texts: list[str]):
    """[len(texts), layers+1, 2, hidden] float32: (last token, mean over prompt) per layer."""
    import torch

    device = next(model.parameters()).device
    out = []
    for t in texts:
        prompt = robust_core.format_prompt(tok, model_id, t, effort)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            hs = model(**ids, output_hidden_states=True).hidden_states
        st = torch.stack(hs, 0)[:, 0].float()  # [layers+1, seq, hidden]
        out.append(torch.stack([st[:, -1], st.mean(1)], 1).cpu().numpy())
    return np.stack(out)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9
    return 1 - num / den


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="default")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()
    key = robust_core.config_key(args.model, args.effort)
    problems = [json.loads(line) for line in open(ROOT / "data/problems/problems.jsonl")][: args.limit]
    model, tok = load_model(args.model)
    t0 = time.time()
    pids, dists = [], []
    for i, p in enumerate(problems):
        texts = [p["problem"]] + self_check_variants(p["problem"])
        r = representations(model, tok, args.model, args.effort, texts)
        dists.append(cosine_distance(r[1:], r[:1]))  # [8, layers+1, 2]
        pids.append(p["pid"])
        if i % 20 == 0:
            print(f"[{key}] {i}/{len(problems)} {(time.time() - t0) / (i + 1):.2f}s/problem", flush=True)
    out = ROOT / f"data/repr/{key}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, pids=np.array(pids), dist=np.stack(dists).astype(np.float32))
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
