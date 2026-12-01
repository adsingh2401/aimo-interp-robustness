"""Does the start of a variant's reasoning predict that its final answer flips? (2026-10-20)

The small models' complete answers are too long to sample per problem at test time (~20 tok/s per
sequence in transformers). If the first N tokens of a variant trace already diverge from the
original's traces when the final answer flips, the self-check only needs short generations.

    python analysis/early_divergence.py

For consistently solved problems (base accuracy >= 0.875), every generic-family variant sample is
labelled "flip" when its final answer differs from the original's majority answer or it was
capped. Prefix features (first N tokens, ~4 characters each) against the original's traces:
- word overlap: max Jaccard similarity of word-trigram sets with any original trace prefix;
- number overlap: Jaccard similarity of the numbers mentioned, against the union over originals;
- early answer: the prefix already states a boxed / "answer is" value equal to the majority.
Reports the sample-level AUC of each feature for predicting a flip.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "analysis"))
from calibrate_sampler import soft_auc  # noqa: E402
from label import load_samples, reference_answers  # noqa: E402
from sample import build_prompts  # noqa: E402
from vllm_utils import read_traces  # noqa: E402

GENERIC = {"rename", "rephrase", "distract", "domain", "typos"}
CONFIGS = ["Skywork__Skywork-OR1-Math-7B@default", "allenai__Olmo-3-7B-Think@default",
           "deepseek-ai__DeepSeek-R1-0528-Qwen3-8B@default", "Qwen__Qwen3.5-4B@default",
           "openai__gpt-oss-120b@high"]
PREFIX_TOKENS = [512, 1024, 2048, 4096]
_WORD = re.compile(r"[A-Za-z]+|\d+")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_EARLY = re.compile(r"\\boxed\{([^{}]*)\}|answer is\s*\$?\\?\(?\s*(-?\d+)", re.IGNORECASE)


def load_traces(cfg: str) -> dict:
    """Full traces when present, else the prefixes shipped with the supplement (datagen/export_prefixes.py)."""
    full = ROOT / f"data/samples/traces/{cfg}.jsonl.gz"
    return read_traces(full if full.exists() else ROOT / f"data/samples/prefixes/{cfg}.jsonl.gz")


def trigrams(text: str) -> set:
    w = _WORD.findall(text.lower())
    return {tuple(w[i : i + 3]) for i in range(len(w) - 2)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def early_answer(text: str) -> str | None:
    found = _EARLY.findall(text)
    if not found:
        return None
    a, b = found[-1]
    return (a or b).strip()


def main() -> None:
    refs = reference_answers()
    active = {(it["pid"], it["vid"]): it["family"] for it in build_prompts(None)}
    for cfg in CONFIGS:
        recs = [r for r in load_samples(ROOT / f"data/samples/{cfg}.jsonl") if (r["pid"], r["vid"]) in active]
        traces = load_traces(cfg)
        by_pid = defaultdict(list)
        for r in recs:
            by_pid[r["pid"]].append(r)
        feats = {n: defaultdict(list) for n in PREFIX_TOKENS}
        flips = []
        for pid, rs in by_pid.items():
            orig = next((r for r in rs if r["family"] == "original"), None)
            if orig is None or pid not in refs or (pid, "o") not in traces:
                continue
            ok = [a == refs[pid] and not t for a, t in zip(orig["answers"], orig["truncated"])]
            if np.mean(ok) < 0.875:
                continue
            majority = Counter(a for a, t in zip(orig["answers"], orig["truncated"]) if not t and a).most_common(1)[0][0]
            otexts = traces[(pid, "o")]
            for r in rs:
                if r["family"] not in GENERIC or (pid, r["vid"]) not in traces:
                    continue
                vtext = traces[(pid, r["vid"])][0]
                flips.append(bool(r["truncated"][0] or r["answers"][0] != majority))
                for n in PREFIX_TOKENS:
                    c = 4 * n
                    v = vtext[:c]
                    vt = trigrams(v)
                    feats[n]["word_overlap"].append(max(jaccard(vt, trigrams(o[:c])) for o in otexts))
                    onums = set().union(*(set(_NUM.findall(o[:c])) for o in otexts))
                    feats[n]["number_overlap"].append(jaccard(set(_NUM.findall(v)), onums))
                    ea = early_answer(v)
                    feats[n]["early_answer_match"].append(1.0 if ea == majority else 0.0 if ea is None else -1.0)
        y = np.array(flips, float)
        print(f"\n{cfg}: {len(y)} variant samples on solved problems, flip rate {y.mean():.3f}")
        for n in PREFIX_TOKENS:
            row = "  ".join(f"{k} AUC {soft_auc(-np.array(v), y):.2f}" for k, v in feats[n].items())
            print(f"  first {n:4d} tokens: {row}")


if __name__ == "__main__":
    main()
