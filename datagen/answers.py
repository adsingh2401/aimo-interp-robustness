"""Answer extraction for labels: read only the model's final response, as a chat server would.

Traces keep special tokens (so extend.py can continue them), which put the end of gpt-oss's
reasoning and the start of its final message on one line:
    ...ANSWER: NaN".<|end|><|start|>assistant<|channel|>final<|message|>ANSWER: NaN
robust_core.extract_answer then reads everything after the first "ANSWER:" on that line as the
answer; a number still parses, NaN does not. Until 2026-10-14 this lost about a third of
gpt-oss-high's no_solution answers. robust_core.extract_answer itself is left unchanged because
the test-time features were built with it.

    python datagen/answers.py            # re-extract every saved sample -> data/samples/answers/
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import robust_core  # noqa: E402

HARMONY_FINAL = "<|channel|>final<|message|>"
# <|end|>, <|im_end|>, <|endoftext|>, and DeepSeek's full-width <｜end▁of▁sentence｜>
_SPECIAL = re.compile(r"<\|[^|<>\s]{1,40}\|>|<｜[^｜<>]{1,40}｜>")


def final_response(text: str) -> str:
    """The part of a completion a chat server returns as content (reasoning removed)."""
    if HARMONY_FINAL in text:
        text = text.rsplit(HARMONY_FINAL, 1)[1]
    elif "<|channel|>" not in text and "assistantfinal" in text:  # gpt-oss trace saved before 2026-10-09
        text = text.rsplit("assistantfinal", 1)[1]
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return _SPECIAL.sub("\n", text)


def answer_of(text: str) -> str | None:
    return robust_core.extract_answer(final_response(text))


def answers_path(key: str) -> Path:
    return ROOT / f"data/samples/answers/{key}.jsonl"


def _read_gz(path: Path):
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    return
    except (EOFError, OSError):
        return


def reextract(key: str) -> tuple[int, int]:
    """Write answers for every sample of one config; returns (samples, answers changed)."""
    from label import load_samples
    from vllm_utils import read_traces

    samples = ROOT / f"data/samples/{key}.jsonl"
    traces = read_traces(ROOT / f"data/samples/traces/{key}.jsonl.gz")
    ext_dir = ROOT / "data/samples/traces/extended"
    continuations = {}
    for f in [ext_dir / f"{key}.jsonl.gz", *sorted(ext_dir.glob(f"{key}.s*.jsonl.gz"))]:
        for t in _read_gz(f) if f.exists() else ():
            continuations[(t["pid"], t["vid"], t["idx"])] = t["continuation"]
    out, n, changed = [], 0, 0
    for r in load_samples(samples, apply_reextracted=False):
        texts = traces.get((r["pid"], r["vid"]))
        answers = list(r["answers"])
        if texts is not None and len(texts) == len(answers):
            for i, text in enumerate(texts):
                a = answer_of(text + continuations.get((r["pid"], r["vid"], i), ""))
                changed += a != answers[i]
                answers[i] = a
        n += len(answers)
        out.append(dict(pid=r["pid"], vid=r["vid"], answers=answers))
    path = answers_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    return n, changed


if __name__ == "__main__":
    for p in sorted((ROOT / "data/samples").glob("*.jsonl")):
        n, changed = reextract(p.stem)
        print(f"{p.stem:55s} {n:6d} samples, {changed:5d} answers changed", flush=True)
