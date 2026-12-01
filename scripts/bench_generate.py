"""Benchmark test-time sampling throughput with plain transformers (the eval container has no vLLM).

    CUDA_VISIBLE_DEVICES=4 python scripts/bench_generate.py --model Qwen/Qwen3.5-4B --batch 8 16 32

For each batch size: k samples of one training problem with the official decoding, max_new_tokens
tokens each; reports aggregate generated tokens/s and wall time. Writes one JSON line per run to
logs/bench_generate.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
from robust_core import MODELS, format_prompt  # noqa: E402
from probe import load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--effort", default="default")
    ap.add_argument("--batch", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--engine", default="generate", choices=["generate", "batch", "static"],
                    help="model.generate, continuous batching via model.generate_batch, or generate with a "
                         "static KV cache (compiled decoding step)")
    args = ap.parse_args()

    import torch

    problem = json.loads(open(ROOT / "data/problems/problems.jsonl").readline())["problem"]
    t0 = time.time()
    model, tok = load_model(args.model)
    load_s = time.time() - t0
    spec = MODELS[args.model]
    ids = tok(format_prompt(tok, args.model, problem, args.effort), return_tensors="pt", add_special_tokens=False)
    ids = {k: v.to(next(model.parameters()).device) for k, v in ids.items()}
    eos_ids = getattr(model.generation_config, "eos_token_id", None)
    eos = {tok.eos_token_id} | set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    eos.discard(None)
    for batch in args.batch:
        torch.manual_seed(0)
        torch.cuda.synchronize()
        t = time.time()
        if args.engine in ("generate", "static"):
            extra = dict(cache_implementation="static") if args.engine == "static" else {}
            out = model.generate(
                **ids, do_sample=True, temperature=spec.temperature, top_p=spec.top_p, top_k=spec.top_k,
                max_new_tokens=args.max_new_tokens, num_return_sequences=batch,
                pad_token_id=tok.pad_token_id or tok.eos_token_id, **extra,
            )
            rows = [row.tolist() for row in out[:, ids["input_ids"].shape[1]:]]
            del out
        else:
            from transformers import GenerationConfig

            cfg = GenerationConfig(do_sample=True, temperature=spec.temperature, top_p=spec.top_p, top_k=spec.top_k,
                                   max_new_tokens=args.max_new_tokens, eos_token_id=sorted(eos),
                                   pad_token_id=tok.pad_token_id or tok.eos_token_id)
            prompt = ids["input_ids"][0].tolist()
            res = model.generate_batch([prompt] * batch, generation_config=cfg, progress_bar=False)
            rows = [o.generated_tokens for o in res.values()]
        torch.cuda.synchronize()
        dt = time.time() - t
        gen = sum(next((i for i, x in enumerate(row) if x in eos), len(row)) for row in rows)
        rec = dict(model=args.model, effort=args.effort, engine=args.engine, batch=batch, max_new_tokens=args.max_new_tokens,
                   seconds=round(dt, 1), tokens=gen, tok_per_s=round(gen / dt, 1), load_s=round(load_s, 1),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        print(rec, flush=True)
        with open(ROOT / "logs/bench_generate.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
