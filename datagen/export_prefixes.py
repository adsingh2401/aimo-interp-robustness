"""Export trace prefixes for the supplement, so the prefix-divergence analyses run without full traces.

    python datagen/export_prefixes.py

The prefix analyses (analysis/early_divergence.py, analysis/early_divergence_problem.py) read at most
the first 4 * 4096 characters of a trace, and only for original and generic-family samples of
consistently solved problems (base accuracy >= 0.875). This writes exactly those prefixes to
data/samples/prefixes/<config_key>.jsonl.gz, in the trace format (pid, vid, texts). The analyses
read full traces when present and these prefixes otherwise; both give the same numbers.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "analysis"))
from early_divergence import CONFIGS, GENERIC  # noqa: E402
from label import load_samples, reference_answers  # noqa: E402
from vllm_utils import read_traces  # noqa: E402

MAX_CHARS = 4 * 4096
MIN_BASE = 0.875


def main() -> None:
    refs = reference_answers()
    out_dir = ROOT / "data/samples/prefixes"
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in CONFIGS:
        traces = read_traces(ROOT / f"data/samples/traces/{cfg}.jsonl.gz")
        recs = load_samples(ROOT / f"data/samples/{cfg}.jsonl")
        solved = set()
        for r in recs:
            if r["family"] == "original" and r["pid"] in refs:
                ok = [a == refs[r["pid"]] and not t for a, t in zip(r["answers"], r["truncated"])]
                if np.mean(ok) >= MIN_BASE:
                    solved.add(r["pid"])
        keep = {(r["pid"], r["vid"]) for r in recs if r["pid"] in solved and (r["family"] in GENERIC or r["family"] == "original")}
        n = 0
        with gzip.open(out_dir / f"{cfg}.jsonl.gz", "wt") as f:
            for (pid, vid), texts in traces.items():
                if (pid, vid) in keep:
                    f.write(json.dumps({"pid": pid, "vid": vid, "texts": [t[:MAX_CHARS] for t in texts]}) + "\n")
                    n += 1
        print(f"{cfg:46s} {len(solved):4d} solved problems, {n:5d} prompts")


if __name__ == "__main__":
    main()
