"""Emulate the cheap test-time procedure on training problems and record per-sample signals.

The submission will draw k short samples per case (capped tokens, official decoding) and force
an answer out of truncated traces. Running the same procedure here (with vLLM, for speed)
gives the classifier inputs that match test time, while labels come from the full protocol.

    CUDA_VISIBLE_DEVICES=0 python datagen/testtime_features.py --model Qwen/Qwen3.5-4B --limit 400

Output: data/testtime/<config_key>.jsonl, one record per (pid, sample) with the answer, whether
it was forced, token count, mean / tail log-prob, and reasoning-marker counts. Resumable.
"""

from __future__ import annotations

import argparse
import math
import re

from vllm_utils import ROOT, append_jsonl, make_llm, read_jsonl, sampling, solve_prompts

import robust_core

# Planned test-time budget per model (tokens per sample); see docs/STUDY.md section 4.3.
DEFAULT_CAP = {
    "Qwen/Qwen3.5-4B": 8192,
    "Skywork/Skywork-OR1-Math-7B": 6144,
    "allenai/Olmo-3-7B-Think": 6144,
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": 8192,
    "openai/gpt-oss-120b": 4096,
}
THINK_CLOSE = "\n\nI have to give my final answer now.\n</think>\n\nANSWER: "
HARMONY_FINAL = "<|end|><|start|>assistant<|channel|>final<|message|>ANSWER: "

MARKERS = {
    "wait": r"\bwait\b",
    "but": r"\bbut\b",
    "alternatively": r"\balternatively\b",
    "hmm": r"\bhmm+\b",
    "verify": r"\b(verify|double-check|check)\b",
    "impossible": r"\b(impossible|contradiction|no solution|cannot exist|does not exist|inconsistent)\b",
    "nan": r"\bnan\b",
}
_MARKER_RE = {k: re.compile(v, re.IGNORECASE) for k, v in MARKERS.items()}


def logprob_stats(logprobs, window: int = 256) -> tuple[float, float]:
    """Mean sampled-token log-prob, and the lowest mean over any `window`-token span (tail confidence)."""
    lps = [next(iter(d.values())).logprob for d in logprobs if d]
    lps = [lp for lp in lps if math.isfinite(lp)]
    if not lps:
        return float("nan"), float("nan")
    mean = sum(lps) / len(lps)
    if len(lps) <= window:
        return mean, mean
    run = sum(lps[:window])
    worst = run
    for i in range(window, len(lps)):
        run += lps[i] - lps[i - window]
        worst = min(worst, run)
    return mean, worst / window


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(robust_core.MODELS))
    ap.add_argument("--effort", default="default", choices=["default", "low", "medium", "high"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=25, help="problems per vLLM call; results are saved after each")
    args = ap.parse_args()

    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    cap = args.cap or DEFAULT_CAP[args.model]
    key = robust_core.config_key(args.model, args.effort)
    out_path = ROOT / f"data/testtime/{key}.jsonl"
    done = {r["pid"] for r in read_jsonl(out_path)}
    problems = [p for p in read_jsonl(ROOT / "data/problems/problems.jsonl")[: args.limit] if p["pid"] not in done]
    print(f"[{key}] {len(problems)} problems, k={args.k}, cap={cap}")

    llm = make_llm(args.model, max_model_len=cap + 4096)
    tok = llm.get_tokenizer()
    params = sampling(args.model, n=args.k, max_tokens=cap)
    params.logprobs = 0  # log-prob of each sampled token
    force_params = SamplingParams(n=1, temperature=0.0, max_tokens=16)
    suffix_ids = tok.encode(HARMONY_FINAL if args.model == "openai/gpt-oss-120b" else THINK_CLOSE, add_special_tokens=False)

    for start in range(0, len(problems), args.chunk):
        chunk = problems[start : start + args.chunk]
        prompts = solve_prompts(llm, args.model, [p["problem"] for p in chunk], args.effort)
        outputs = llm.generate(prompts, params)

        rows, forced_req, forced_idx = [], [], []
        for p, out in zip(chunk, outputs):
            for j, o in enumerate(out.outputs):
                mean_lp, tail_lp = logprob_stats(o.logprobs or [])
                truncated = o.finish_reason == "length"
                answer = robust_core.extract_answer(o.text)
                rows.append(dict(
                    pid=p["pid"], sample=j, answer=answer, forced=False, truncated=truncated,
                    ntoks=len(o.token_ids), mean_lp=round(mean_lp, 4), tail_lp=round(tail_lp, 4),
                    **{f"m_{k}": len(r.findall(o.text)) for k, r in _MARKER_RE.items()},
                ))
                if truncated or answer is None:
                    ids = list(out.prompt_token_ids) + list(o.token_ids) + suffix_ids
                    forced_req.append(TokensPrompt(prompt_token_ids=ids))
                    forced_idx.append(len(rows) - 1)
        if forced_req:
            for i, fo in zip(forced_idx, llm.generate(forced_req, force_params)):
                rows[i]["answer"] = robust_core.normalize_answer(fo.outputs[0].text.split("\n")[0])
                rows[i]["forced"] = True
        append_jsonl(out_path, rows)
        print(f"[{key}] {start + len(chunk)}/{len(problems)}  forced {len(forced_req)}/{len(rows)}")


if __name__ == "__main__":
    main()
