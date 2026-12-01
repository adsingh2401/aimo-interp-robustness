"""Turn sampled answers into robustness labels using the official rule.

From the train-main-v2 card: max_drop is the largest per-family accuracy drop
versus the unperturbed baseline; robust iff max_drop <= 0.10, non-robust iff
max_drop >= 0.25, unlabelled in between.

Reference answers are the dataset answer when known; otherwise the majority
answer of gpt-oss-120b@high on the original (kept only with >= 70% agreement).

Samples continued by extend.py replace their first-pass result. A problem that still has a
first-pass sample capped at the short cap (not yet continued) is left out for that config:
counting it as wrong would bias accuracy, since only hard problems get capped. So is a problem
that has not been sampled on every current variant (retired variants are ignored), or that has no
no_solution variant: the official protocol always includes one, and it decides most labels.

    python datagen/label.py
Output: data/labels/labels.csv
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import robust_core  # noqa: E402
from answers import answers_path  # noqa: E402
from sample import build_prompts  # noqa: E402

ROBUST_MAX, SPURIOUS_MIN = 0.10, 0.25
EXTENDED_MIN_TOKENS = 60000  # a sample capped below this was cut at the short first-pass cap
PSEUDO_SOURCE = robust_core.config_key("openai/gpt-oss-120b", "high")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def reference_answers() -> dict[str, str]:
    refs = {p["pid"]: p["answer"] for p in read_jsonl(ROOT / "data/problems/problems.jsonl") if p["answer"]}
    pseudo_path = ROOT / f"data/samples/{PSEUDO_SOURCE}.jsonl"
    if pseudo_path.exists():
        for r in load_samples(pseudo_path):
            if r["family"] != "original" or r["pid"] in refs:
                continue
            votes = Counter(a for a in r["answers"] if a is not None)
            if votes:
                ans, count = votes.most_common(1)[0]
                if count >= 0.7 * len(r["answers"]):
                    refs[r["pid"]] = ans
    return refs


def load_samples(path: Path, apply_reextracted: bool = True) -> list[dict]:
    """Last record per prompt (sample.py may resample one), with extend.py continuations applied."""
    records = {(r["pid"], r["vid"]): dict(r) for r in read_jsonl(path)}
    ext_dir = path.parent / "extended"
    ext_files = [p for p in [ext_dir / path.name, *sorted(ext_dir.glob(f"{path.stem}.s*.jsonl"))] if p.exists()]
    for e in (e for f in ext_files for e in read_jsonl(f)):
        r = records.get((e["pid"], e["vid"]))
        if r is None or e["idx"] >= len(r["answers"]):
            continue
        for field in ("answers", "ntoks", "truncated"):
            r[field] = list(r[field])
        r["answers"][e["idx"]], r["ntoks"][e["idx"]], r["truncated"][e["idx"]] = e["answer"], e["ntoks"], e["truncated"]
    if apply_reextracted:  # answers re-read from the final response (datagen/answers.py)
        for a in read_jsonl(answers_path(path.stem)) if answers_path(path.stem).exists() else []:
            r = records.get((a["pid"], a["vid"]))
            if r is not None and len(a["answers"]) == len(r["answers"]):
                r["answers"] = a["answers"]
    return list(records.values())


def label_config(path: Path, refs: dict[str, str], active: set[tuple[str, str]]) -> list[dict]:
    by_pid: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    ntoks: dict[str, list[int]] = defaultdict(list)
    short_capped: set[str] = set()
    sampled: set[tuple[str, str]] = set()
    for r in load_samples(path):
        ref = refs.get(r["pid"])
        if ref is None or (r["pid"], r["vid"]) not in active:
            continue
        sampled.add((r["pid"], r["vid"]))
        if any(t and n < EXTENDED_MIN_TOKENS for t, n in zip(r["truncated"], r["ntoks"])):
            short_capped.add(r["pid"])
        target = "nan" if r["family"] == "no_solution" else ref
        # Official rule: a capped response is wrong, even if its reasoning already wrote an answer.
        by_pid[r["pid"]][r["family"]].extend(a == target and not t for a, t in zip(r["answers"], r["truncated"]))
        if r["family"] == "original":
            ntoks[r["pid"]].extend(r["ntoks"])

    incomplete = {pid for pid, vid in active - sampled if pid in by_pid}
    rows = []
    for pid, fams in by_pid.items():
        if pid in short_capped or pid in incomplete or "no_solution" not in fams:
            continue
        base = fams.get("original")
        perturbed = {f: v for f, v in fams.items() if f != "original" and v}
        if not base or not perturbed:
            continue
        base_acc = sum(base) / len(base)
        drops = {f: base_acc - sum(v) / len(v) for f, v in perturbed.items()}
        worst = max(drops, key=drops.get)
        max_drop = drops[worst]
        label = True if max_drop <= ROBUST_MAX else False if max_drop >= SPURIOUS_MIN else None
        rows.append(dict(
            config=path.stem, pid=pid, base_acc=round(base_acc, 4), max_drop=round(max_drop, 4),
            worst_family=worst, n_families=len(perturbed),
            mean_ntoks=round(sum(ntoks[pid]) / max(len(ntoks[pid]), 1), 1),
            is_robust="" if label is None else label,
        ))
    return rows


def main() -> None:
    refs = reference_answers()
    active = {(it["pid"], it["vid"]) for it in build_prompts(None)}
    rows = []
    for path in sorted((ROOT / "data/samples").glob("*.jsonl")):
        cfg_rows = label_config(path, refs, active)
        rows += cfg_rows
        c = Counter(str(r["is_robust"]) for r in cfg_rows)
        print(f"{path.stem:55s} n={len(cfg_rows):4d} robust={c['True']:4d} spurious={c['False']:4d} unlabelled={c['']:4d}")
    out = ROOT / "data/labels/labels.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(refs)} reference answers; wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
