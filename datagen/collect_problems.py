"""Collect integer-answer olympiad problems into data/problems/problems.jsonl.

Uses the Hugging Face datasets-server JSON API, so it needs only the standard
library and network access. Rows with no known answer (the official train/val
problems) get answer=None; datagen/pseudo_answers.py fills them in later.

    python datagen/collect_problems.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
from robust_core import normalize_answer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/problems/problems.jsonl"

# (dataset, config, split, problem field, answer field or None)
SOURCES = [
    ("aimo-interp/train-main-v2", "default", "train", "problem", None),
    ("aimo-interp/val-sample", "default", "validation", "original_problem", None),
    ("di-zhang-fdu/AIME_1983_2024", "default", "train", "Question", "Answer"),
    ("MathArena/aime_2025", "default", "train", "problem", "answer"),
    ("MathArena/hmmt_feb_2025", "default", "train", "problem", "answer"),
    ("AI-MO/aimo-validation-amc", "default", "train", "problem", "answer"),
]


def fetch_rows(dataset: str, config: str, split: str):
    offset = 0
    while True:
        query = urllib.parse.urlencode(
            dict(dataset=dataset, config=config, split=split, offset=offset, length=100)
        )
        with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60) as r:
            page = json.load(r)
        rows = [item["row"] for item in page["rows"]]
        yield from rows
        offset += len(rows)
        if not rows or offset >= page.get("num_rows_total", 0):
            return


def text_key(problem: str) -> str:
    return re.sub(r"\s+", " ", problem).strip().lower()


def main() -> None:
    seen: dict[str, dict] = {}
    for dataset, config, split, pfield, afield in SOURCES:
        kept = 0
        for row in fetch_rows(dataset, config, split):
            problem = (row.get(pfield) or "").strip()
            if not problem:
                continue
            answer = normalize_answer(str(row[afield])) if afield else None
            if afield and (answer is None or answer == "nan" or not re.fullmatch(r"-?\d+", answer)):
                continue  # keep integer-answer problems only
            key = text_key(problem)
            if key in seen:
                if seen[key]["answer"] is None and answer is not None:
                    seen[key]["answer"] = answer
                if dataset not in seen[key]["sources"]:
                    seen[key]["sources"].append(dataset)
                continue
            pid = hashlib.sha1(key.encode()).hexdigest()[:10]
            year = int(row["Year"]) if str(row.get("Year", "")).isdigit() else None
            seen[key] = dict(pid=pid, problem=problem, answer=answer, sources=[dataset], year=year)
            kept += 1
        print(f"{dataset}: +{kept}")

    # Priority order, so `--limit N` always means "the N most useful problems" and a run can be
    # extended later by raising N: official problems, then recent competitions (closest to the
    # AIMO3 test set and least memorized), then AMC, then older AIME.
    def tier(rec: dict) -> int:
        src = rec["sources"]
        if any(s.startswith("aimo-interp/") for s in src):
            return 0
        if any(s.startswith("MathArena/") for s in src) or (rec.get("year") or 0) >= 2015:
            return 1
        if "AI-MO/aimo-validation-amc" in src:
            return 2
        return 3

    records = sorted(seen.values(), key=lambda r: (tier(r), hashlib.sha1(r["pid"].encode()).hexdigest()))
    for r in records:
        r["tier"] = tier(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    n_unknown = sum(r["answer"] is None for r in seen.values())
    tiers = [sum(r["tier"] == t for r in records) for t in range(4)]
    print(f"wrote {len(seen)} problems ({n_unknown} without answers), tiers {tiers} -> {OUT}")


if __name__ == "__main__":
    main()
