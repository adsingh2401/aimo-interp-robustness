"""Continue first-pass samples that hit the token cap, up to a longer cap.

sample.py uses a 24k cap to keep the first pass affordable, but the official labels allow 100k
tokens and count a capped response as wrong. Continuing a capped trace from its saved text with
the same decoding is a draw from the longer-cap distribution, so only the extra tokens are paid for.

    CUDA_VISIBLE_DEVICES=0 python datagen/extend.py --model Qwen/Qwen3.5-4B --limit 100
    CUDA_VISIBLE_DEVICES=0 python datagen/extend.py --model Qwen/Qwen3.5-4B --limit 100 --families original

Output: data/samples/extended/<config_key>.jsonl, one record per continued sample
(pid, vid, idx, answer, ntoks, truncated); label.py applies them over the first pass.
Continuation texts go to data/samples/traces/extended/<config_key>.jsonl.gz. Resumable.

--shard i/n splits the work across GPUs (outputs get a .s<i> suffix; every reader merges them).
--claim instead lets any number of workers join at any time: each claims whole problems through
lock files in data/samples/extended/claims/<key>/. Both go problem by problem, so complete
problems accumulate and the run can stop anytime.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import socket
from pathlib import Path

from sample import build_prompts
from vllm_utils import ROOT, append_jsonl, make_llm, read_jsonl, read_traces, sampling, seed_for

import robust_core
from answers import answer_of

EXTEND_CAP = 65536
# Olmo-3's context window is 64k (max_position_embeddings); its traces can only grow to that.
MAX_CONTEXT = {"allenai/Olmo-3-7B-Think": 65536}

# Traces saved before 2026-10-09 had special tokens stripped; gpt-oss's harmony markers then read
# "analysis..." / "assistantfinal...". Restore them so the continuation sees the real format.
HARMONY_ANALYSIS = "<|channel|>analysis<|message|>"
HARMONY_TO_FINAL = "<|end|><|start|>assistant<|channel|>final<|message|>"


def restore_harmony(text: str) -> str:
    if "<|channel|>" in text:
        return text
    if text.startswith("analysis"):
        text = HARMONY_ANALYSIS + text[len("analysis"):]
    return text.replace("assistantfinal", HARMONY_TO_FINAL, 1)


def output_files(key: str) -> list[Path]:
    """The unsharded continuation file plus any shard files (<key>.s<i>.jsonl)."""
    ext = ROOT / "data/samples/extended"
    return [p for p in [ext / f"{key}.jsonl", *sorted(ext.glob(f"{key}.s*.jsonl"))] if p.exists()]


class Claims:
    """Whole-problem claims shared by --claim workers on this host."""

    def __init__(self, key: str):
        self.dir = ROOT / "data/samples/extended/claims" / key
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in self.dir.iterdir():  # release claims of workers that died
            host, pid = f.read_text().split()
            if host == socket.gethostname() and not os.path.exists(f"/proc/{pid}"):
                f.unlink(missing_ok=True)

    def take(self, pid: str) -> bool:
        try:
            fd = os.open(self.dir / pid, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
        os.close(fd)
        return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(robust_core.MODELS))
    ap.add_argument("--effort", default="default", choices=["default", "low", "medium", "high"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems")
    ap.add_argument("--cap", type=int, default=EXTEND_CAP, help="total completion tokens after continuing")
    ap.add_argument("--families", nargs="*", default=None, help="only these families, e.g. original")
    ap.add_argument("--chunk", type=int, default=64, help="samples per vLLM call; results are saved after each")
    ap.add_argument("--shard", default=None, help="i/n: only samples whose hash mod n is i")
    ap.add_argument("--claim", action="store_true", help="claim whole problems; workers can join anytime")
    ap.add_argument("--reverse", action="store_true",
                    help="with --claim, take problems from the end (to work alongside an unclaimed run going forward)")
    ap.add_argument("--skip-head", type=int, default=0,
                    help="skip the first N pending samples (the batch an unsharded run is still working on)")
    args = ap.parse_args()

    from vllm.inputs import TokensPrompt

    key = robust_core.config_key(args.model, args.effort)
    suffix = f".s{args.shard.split('/')[0]}" if args.shard else f".sw{os.getpid()}" if args.claim else ""
    out_path = ROOT / f"data/samples/extended/{key}{suffix}.jsonl"
    text_path = ROOT / f"data/samples/traces/extended/{key}{suffix}.jsonl.gz"
    prompts = {(it["pid"], it["vid"]): it["text"] for it in build_prompts(args.limit)}
    records = {(r["pid"], r["vid"]): r for r in read_jsonl(ROOT / f"data/samples/{key}.jsonl")}
    traces = read_traces(ROOT / f"data/samples/traces/{key}.jsonl.gz")
    done = {(r["pid"], r["vid"], r["idx"]) for f in output_files(key) for r in read_jsonl(f)}

    pending, missing = [], 0
    for (pid, vid), r in records.items():
        if (pid, vid) not in prompts or (args.families and r["family"] not in args.families):
            continue
        for idx, truncated in enumerate(r["truncated"]):
            if not truncated or (pid, vid, idx) in done:
                continue
            texts = traces.get((pid, vid))
            if texts is None or idx >= len(texts):
                missing += 1  # sample.py resamples such records; extend them on a later run
                continue
            pending.append(dict(pid=pid, vid=vid, idx=idx, family=r["family"], text=texts[idx]))
    pending.sort(key=lambda p: p["family"] != "original")
    pending = pending[args.skip_head:]
    order: dict[str, int] = {}
    for pid, _ in prompts:
        order.setdefault(pid, len(order))
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        pending = [p for p in pending if seed_for(p["pid"], p["vid"], p["idx"]) % n == i]
        pending.sort(key=lambda p: (p["family"] != "original", order[p["pid"]], p["vid"], p["idx"]))
    if args.claim:
        pending.sort(key=lambda p: (order[p["pid"]], p["family"] != "original", p["vid"], p["idx"]))
    print(f"[{key}] {len(pending)} capped samples to continue to {args.cap} tokens "
          f"({len(done)} done, {missing} without a saved trace)")
    if not pending:
        return

    max_len = min(args.cap + 4096, MAX_CONTEXT.get(args.model, 1 << 30))
    llm = make_llm(args.model, max_model_len=max_len)
    tok = llm.get_tokenizer()
    is_harmony = args.model == "openai/gpt-oss-120b"

    if args.claim:
        claims, by_pid = Claims(key), {}
        for p in pending:
            by_pid.setdefault(p["pid"], []).append(p)

        def claimed_chunks():
            """Claim problems in order until a chunk is full; a problem is never split."""
            chunk = []
            for pid, items in (reversed(by_pid.items()) if args.reverse else by_pid.items()):
                if claims.take(pid):
                    chunk += items
                    if len(chunk) >= args.chunk:
                        yield chunk
                        chunk = []
            if chunk:
                yield chunk

        chunks = claimed_chunks()
    else:
        chunks = (pending[s : s + args.chunk] for s in range(0, len(pending), args.chunk))

    n_done = 0
    for chunk in chunks:
        reqs, params, kept = [], [], []
        for p in chunk:
            text = restore_harmony(p["text"]) if is_harmony else p["text"]
            prompt = robust_core.format_prompt(tok, args.model, prompts[(p["pid"], p["vid"])], args.effort)
            prompt_ids = tok.encode(prompt, add_special_tokens=False)
            gen_ids = tok.encode(text, add_special_tokens=False)
            budget = min(args.cap - len(gen_ids), max_len - len(prompt_ids) - len(gen_ids))
            if budget <= 0:
                continue
            sp = sampling(args.model, n=1, max_tokens=budget, seed=seed_for(key, p["pid"], p["vid"], p["idx"], "extend"))
            sp.skip_special_tokens = False
            reqs.append(TokensPrompt(prompt_token_ids=prompt_ids + gen_ids))
            params.append(sp)
            kept.append((p, text, len(gen_ids)))
        outputs = llm.generate(reqs, params) if reqs else []
        records_out, texts_out = [], []
        for (p, text, n_prev), out in zip(kept, outputs):
            o = out.outputs[0]
            records_out.append(dict(
                pid=p["pid"], vid=p["vid"], idx=p["idx"], family=p["family"],
                answer=answer_of(text + o.text),
                ntoks=n_prev + len(o.token_ids), truncated=o.finish_reason == "length",
            ))
            texts_out.append(dict(pid=p["pid"], vid=p["vid"], idx=p["idx"], continuation=o.text))
        append_jsonl(out_path, records_out)
        text_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(text_path, "at") as f:
            for t in texts_out:
                f.write(json.dumps(t) + "\n")
        still = sum(r["truncated"] for r in records_out)
        n_done += len(chunk)
        print(f"[{key}] {n_done}/{len(pending)}  still capped at {args.cap}: {still}/{len(records_out)}", flush=True)


if __name__ == "__main__":
    main()
