"""Sample one target configuration on every original problem and its variants.

    CUDA_VISIBLE_DEVICES=0 python datagen/sample.py --model Qwen/Qwen3.5-4B
    CUDA_VISIBLE_DEVICES=3 python datagen/sample.py --model openai/gpt-oss-120b --effort low

Output: data/samples/<config_key>.jsonl, one record per prompt with the n
extracted answers, completion token counts, and truncation flags. Full traces
(special tokens kept, so extend.py can continue them exactly) go to
data/samples/traces/<config_key>.jsonl.gz. Resumable: a prompt counts as done only
once its trace is saved, so records from before traces were kept for every family
are sampled again (label.py keeps the last record per prompt).
"""

from __future__ import annotations

import argparse
import gzip
import json

from vllm_utils import ROOT, append_jsonl, make_llm, read_jsonl, read_traces, sampling, seed_for, solve_prompts

import robust_core
from answers import answer_of


def build_prompts(limit: int | None) -> list[dict]:
    problems = read_jsonl(ROOT / "data/problems/problems.jsonl")[:limit]
    keep = {p["pid"] for p in problems}
    items = [dict(pid=p["pid"], family="original", vid="o", text=p["problem"]) for p in problems]
    # vids are positional per pid, so variants are only ever appended; replaced ones are listed in
    # retired.jsonl (perturb.py --no-solution-v2) and skipped here, keeping every other vid stable.
    retired = {(r["pid"], r["vid"]) for r in read_jsonl(ROOT / "data/perturbed/retired.jsonl")}
    counters: dict[str, int] = {}
    for v in read_jsonl(ROOT / "data/perturbed/variants.jsonl"):
        if v["family"] == "_done" or v["pid"] not in keep:
            continue
        i = counters.get(v["pid"], 0)
        counters[v["pid"]] = i + 1
        if (v["pid"], f"v{i}") not in retired:
            items.append(dict(pid=v["pid"], family=v["family"], vid=f"v{i}", text=v["text"]))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(robust_core.MODELS))
    ap.add_argument("--effort", default="default", choices=["default", "low", "medium", "high"])
    ap.add_argument("--n", type=int, default=8, help="samples per original and per no_solution variant")
    ap.add_argument("--n-generic", type=int, default=1, help="samples per generic-family variant (official: 1)")
    # Official labels allow 100k tokens and count a capped response as wrong; 24k is our
    # cost compromise. Keep it identical across configs and record truncation.
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems")
    ap.add_argument("--chunk", type=int, default=50, help="prompts per vLLM call; results are saved after each")
    args = ap.parse_args()

    key = robust_core.config_key(args.model, args.effort)
    out_path = ROOT / f"data/samples/{key}.jsonl"
    trace_path = ROOT / f"data/samples/traces/{key}.jsonl.gz"
    done = set(read_traces(trace_path))
    items = [it for it in build_prompts(args.limit) if (it["pid"], it["vid"]) not in done]
    # Originals first so base accuracy is available early.
    items.sort(key=lambda it: it["family"] != "original")
    print(f"[{key}] {len(items)} prompts to sample ({len(done)} done)")

    llm = make_llm(args.model, max_model_len=args.max_tokens + 4096)

    def params_for(item: dict):
        # One seed per prompt: a shared seed couples the samples of near-identical prompts (an
        # original and its typos / rename variants), which shrinks measured accuracy drops.
        n = args.n if item["family"] in ("original", "no_solution") else args.n_generic
        p = sampling(args.model, n=n, max_tokens=args.max_tokens, seed=seed_for(key, item["pid"], item["vid"]))
        p.skip_special_tokens = False  # keep harmony / think markers so traces can be continued
        return p

    for start in range(0, len(items), args.chunk):
        chunk = items[start : start + args.chunk]
        per_item = [params_for(c) for c in chunk]
        outputs = llm.generate(solve_prompts(llm, args.model, [c["text"] for c in chunk], args.effort), per_item)
        records, traces = [], []
        for item, out in zip(chunk, outputs):
            texts = [o.text for o in out.outputs]
            records.append(dict(
                pid=item["pid"], vid=item["vid"], family=item["family"],
                answers=[answer_of(t) for t in texts],
                ntoks=[len(o.token_ids) for o in out.outputs],
                truncated=[o.finish_reason == "length" for o in out.outputs],
            ))
            traces.append(dict(pid=item["pid"], vid=item["vid"], texts=texts))
        # Records first: a prompt whose trace is missing is resampled, and label.py keeps the last record.
        append_jsonl(out_path, records)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace_path, "at") as f:
            for t in traces:
                f.write(json.dumps(t) + "\n")
        print(f"[{key}] {start + len(chunk)}/{len(items)}")


if __name__ == "__main__":
    main()
