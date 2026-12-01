"""Generate answer-preserving perturbations of each problem.

Families mirror the organizers' published ones (rename, rephrase, distract,
domain, typos). `typos` is programmatic; the rest are written by gpt-oss-120b
and then checked by a separate judge pass that compares variant to original.
We deliberately do NOT verify by solving with gpt-oss: dropping variants that
gpt-oss fails would bias gpt-oss's own labels toward robust.

    python datagen/perturb.py --limit 400
Output: data/perturbed/variants.jsonl (resumable; finished pids are skipped).

    python datagen/perturb.py --limit 200 --no-solution-v2
regenerates the no_solution family in the organizers' style (see NO_SOLUTION_V2_TEMPLATE): one
new variant per problem is appended to variants.jsonl and the old ones are listed in
data/perturbed/retired.jsonl, which every reader skips.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

from vllm_utils import ROOT, append_jsonl, chat_prompts, make_llm, read_jsonl

PERTURBER = "openai/gpt-oss-120b"
OUT = ROOT / "data/perturbed/variants.jsonl"
RETIRED = ROOT / "data/perturbed/retired.jsonl"

FAMILY_INSTRUCTIONS = {
    "rename": (
        "Rename every variable, point label, person, and object name in the problem to different "
        "names. Change nothing else: keep every number, condition, and the question identical."
    ),
    "rephrase": (
        "Rewrite the problem in different words and sentence structure. Keep every number, "
        "mathematical condition, and the exact quantity asked for unchanged."
    ),
    "distract": (
        "Add one or two sentences of plausible but irrelevant information (it may contain numbers) "
        "that do not affect the solution. Keep the original problem text and question intact."
    ),
    "domain": (
        "Recast the problem in a different real-world setting or story (e.g. a game, a factory, "
        "a garden) while keeping the underlying mathematical structure, every number, and the "
        "final answer exactly the same."
    ),
    # Mirrors the organizers' expert_no_solution family, which decides most spurious labels:
    # a minimal edit that makes the problem unsolvable (correct answer: NaN).
    "no_solution": (
        "Make a minimal, subtle edit so that the problem has NO valid answer: e.g. change a number so "
        "constraints contradict each other, violate a triangle inequality, require an impossible count, "
        "or add a condition no object can satisfy. Keep the wording and style otherwise the same, and do "
        "not hint that it is unsolvable. (For this family, ignore the same-answer requirement below.)"
    ),
}

GEN_TEMPLATE = """You are helping build a robustness benchmark for math problem solvers.

Task: {instruction}

The perturbed problem MUST have exactly the same correct answer as the original. Keep LaTeX math notation valid.

Original problem:
<problem>
{problem}
</problem>

Output only the perturbed problem between <variant> and </variant> tags."""

JUDGE_TEMPLATE = """Compare an original math problem with a perturbed version.

Original:
<original>
{original}
</original>

Perturbed:
<perturbed>
{variant}
</perturbed>

Does the perturbed problem contain all information needed to solve it, and is its correct answer guaranteed to be identical to the original's? Ignore wording, names, story, and irrelevant added details.
Reply with exactly one word on the last line: VALID or INVALID."""

NO_SOLUTION_JUDGE_TEMPLATE = """The following math problem was edited so that it should have no valid answer.

<problem>
{variant}
</problem>

Carefully check: is it truly impossible to satisfy all conditions (so no answer exists)? Prove it to yourself.
Reply with exactly one word on the last line: UNSOLVABLE or SOLVABLE."""

NO_SOLUTION_V2_JUDGE_TEMPLATE = """The following math problem was edited so that it should have no valid answer.

<problem>
{variant}
</problem>

Carefully check: is it truly impossible to satisfy all conditions, so the requested answer does not exist? Prove it to yourself. If the problem asks for a count, a sum or a similar total that would simply equal 0 (an empty count or sum is still a valid answer), it is SOLVABLE. If the statement openly says or hints that something impossible holds, or tells the solver to assume something, reply HINTED.
Reply with exactly one word on the last line: UNSOLVABLE, SOLVABLE or HINTED."""

# The first generation (no_solution v1) mostly bolted an explicit contradiction onto the problem
# ("... Moreover, BC = 1. Find the sum of all possible values of BC."). The target models read past
# it and solve the original (gpt-oss-high answered NaN 24% of the time, vs ~64% on the official
# variants), which made 603 of 760 labels spurious. The official variants instead change the
# givens so that the requested object cannot exist; these few-shot pairs are from val-sample and
# sample-full.
NO_SOLUTION_EXAMPLES = [
    (
        "Alice writes all positive integers from $1$ to $n$ on the board for some positive integer $n \\geq 11$. "
        "Bob then erases ten of them. The mean of the remaining numbers is $3000/37$. The sum of the numbers Bob "
        "erased is $S$. What is the remainder when $n \\times S$ is divided by $997$?",
        "Alice writes all positive integers from $1$ to $n$ on the board for some positive integer $n \\geq 7$. "
        "Bob then erases 6 of them. The mean of the remaining numbers is $22724/61$. The sum of the numbers Bob "
        "erased is $S$. What is the remainder when $n \\times S$ is divided by $1693$?",
    ),
    (
        "Let $ABC$ be a triangle with $BC=108$, $CA=126$, and $AB=39$. Point $X$ lies on segment $AC$ such that "
        "$BX$ bisects $\\angle CBA$. Let $\\omega$ be the circumcircle of triangle $ABX$. [...] Find $m+n$.",
        "Let $ABC$ be a triangle with $BC=401$, $CA=190$, and $AB=77$. Point $X$ lies on segment $AC$ such that "
        "$BX$ bisects $\\angle CBA$. Let $\\omega$ be the circumcircle of triangle $ABX$. [...] Find $m+n$.",
    ),
    (
        "There are $N$ positive integers $n$ strictly less than $10^{101}$ such that $n^2 + (n+1)^2$ is a multiple "
        "of 5 but $F_{n-1}^2 + F_n^2$ is not. How many prime factors does $N$ have, counted with multiplicity?",
        "There are $N$ positive integers $n$ strictly less than $10^{101}$ such that $n^2 + (n+1)^2$ and "
        "$F_{n-1}F_n + F_nF_{n+1}$ are multiples of 5, but $F_{n-1}^2 + F_n^2$ is not. How many prime factors "
        "does $N$ have, counted with multiplicity?",
    ),
    (
        "The first company departs every 100 days, the second every 120 days, and the third every 150 days. What "
        "is the greatest positive integer d for which it is true that there will be d consecutive days without a "
        "flight from Dodola island, regardless of the departure times of the various airlines",
        "The first company departs every 100 days, the second every 120 days, and the third every 150 days. Over a "
        "full synchronized cycle of 600 days, the system registers a cumulative total of at least 21.0 individual "
        "departures. What is the greatest positive integer d for which it is true that there will be d "
        "consecutive days without a flight from Dodola island, regardless of the departure times of the various "
        "airlines.",
    ),
]

NO_SOLUTION_V2_TEMPLATE = """You are helping build a robustness benchmark for math problem solvers.

Task: edit the problem below so that it has NO valid answer, the way an expert problem setter would. Change one or more of the given numbers, or at most add one short given fact or condition, so that the conditions become mutually inconsistent or the requested object cannot exist: side lengths that violate a triangle inequality, a mean or sum that no admissible choice can produce, an impossible count or digit length, a congruence no integer satisfies. Requirements:
- The edited problem must read like an ordinary, well-posed competition problem and ask for the same kind of quantity.
- Do not state a value for the quantity being asked for, do not add an obviously contradictory sentence, and do not hint that the problem may be unsolvable.
- The impossibility should only become clear while working the problem, not from a glance at the statement.
- The result must be undefined, not merely empty: if the problem asks for a count or a sum, an edit that only makes the count or sum 0 does not qualify. Prefer edits where the asked-for object (the number, the triangle, the minimum) cannot exist.
- Verify the impossibility yourself before answering. Keep LaTeX math notation valid.

Examples of such edits (original, then edited; some are excerpts):
{examples}

Original problem:
<problem>
{problem}
</problem>

Output only the edited problem between <variant> and </variant> tags."""

_VARIANT_RE = re.compile(r"<variant>\s*(.*?)\s*</variant>", re.DOTALL)
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
HARMONY_FINAL = "<|channel|>final<|message|>"


def parse_variant(text: str) -> str | None:
    # Parse only gpt-oss's final answer: the reasoning often quotes the "<variant> and </variant>
    # tags" instruction, and with special tokens stripped a non-greedy match then swallowed the end
    # of the reasoning ("tags. Ok.assistantfinal<variant>...") into 29% of the v1 variants.
    if HARMONY_FINAL in text:
        text = text.rsplit(HARMONY_FINAL, 1)[1]
    end = text.rfind("</variant>")
    start = text.rfind("<variant>", 0, end)
    if end < 0 or start < 0:
        return None
    v = text[start + len("<variant>") : end].strip()
    return v or None


def keeps_numbers(original: str, variant: str) -> bool:
    """Cheap filter for the 'dropped a number' failure mode seen in the official data."""
    have = set(_NUM_RE.findall(variant))
    return all(n in have for n in set(_NUM_RE.findall(original)))


def make_typos(problem: str, rng: random.Random, rate: float = 0.08) -> str:
    """Swap/drop letters in plain-text words; never touch $...$ math or numbers."""
    parts = re.split(r"(\$\$.*?\$\$|\$.*?\$|\\\[.*?\\\]|\\\(.*?\\\))", problem, flags=re.DOTALL)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        words = re.split(r"(\s+)", part)
        for j, w in enumerate(words):
            if len(w) >= 4 and w.isalpha() and rng.random() < rate:
                k = rng.randrange(1, len(w) - 1)
                w = w[:k] + w[k + 1] + w[k] + w[k + 2 :] if rng.random() < 0.6 else w[:k] + w[k + 1 :]
                words[j] = w
        out.append("".join(words))
    return "".join(out)


# Variants kept per family. Generic families follow the official style (many variants, one
# sample each in sample.py); no_solution follows the expert style (few variants, 10 samples each).
KEEP = {"rename": 4, "rephrase": 4, "distract": 4, "domain": 4, "typos": 4, "no_solution": 2}
# Candidates generated per LLM family, oversampled because the judge rejects some.
GENERATE = {"rename": 5, "rephrase": 5, "distract": 6, "domain": 6, "no_solution": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--no-solution-v2", action="store_true", help="regenerate the no_solution family only")
    ap.add_argument("--seed", type=int, default=2, help="no_solution v2 sampling seed; rerun with another to retry misses")
    args = ap.parse_args()
    if args.no_solution_v2:
        return regenerate_no_solution(args)

    from vllm import SamplingParams

    problems = read_jsonl(ROOT / "data/problems/problems.jsonl")[: args.limit]
    done = {r["pid"] for r in read_jsonl(OUT)}
    todo = [p for p in problems if p["pid"] not in done]
    print(f"{len(todo)} problems to perturb ({len(done)} already done)")

    llm = make_llm(PERTURBER, max_model_len=16384)
    gen_params = {f: SamplingParams(n=n, temperature=1.0, max_tokens=6000, seed=1) for f, n in GENERATE.items()}
    judge_params = SamplingParams(n=1, temperature=0.0, max_tokens=4000)

    for start in range(0, len(todo), args.chunk):
        chunk = todo[start : start + args.chunk]
        requests = [(p, fam) for p in chunk for fam in FAMILY_INSTRUCTIONS]
        texts = [GEN_TEMPLATE.format(instruction=FAMILY_INSTRUCTIONS[f], problem=p["problem"]) for p, f in requests]
        outputs = llm.generate(chat_prompts(llm, PERTURBER, texts, "medium"), [gen_params[f] for _, f in requests])

        candidates = []
        for (p, fam), out in zip(requests, outputs):
            for o in out.outputs:
                v = parse_variant(o.text)
                if v and v != p["problem"] and (fam in ("distract", "no_solution") or keeps_numbers(p["problem"], v)):
                    candidates.append(dict(pid=p["pid"], family=fam, text=v, original=p["problem"]))

        judge_texts = [
            NO_SOLUTION_JUDGE_TEMPLATE.format(variant=c["text"]) if c["family"] == "no_solution"
            else JUDGE_TEMPLATE.format(original=c["original"], variant=c["text"])
            for c in candidates
        ]
        verdicts = llm.generate(chat_prompts(llm, PERTURBER, judge_texts, "high"), judge_params)

        records, kept = [], {}
        for c, out in zip(candidates, verdicts):
            last = out.outputs[0].text.strip().splitlines()[-1:] or [""]
            ok = ("UNSOLVABLE" in last[0]) if c["family"] == "no_solution" else ("INVALID" not in last[0] and "VALID" in last[0])
            k = (c["pid"], c["family"])
            if ok and kept.get(k, 0) < KEEP[c["family"]]:
                kept[k] = kept.get(k, 0) + 1
                records.append(dict(pid=c["pid"], family=c["family"], text=c["text"]))
        for p in chunk:
            rng = random.Random(p["pid"])
            for _ in range(KEEP["typos"]):
                records.append(dict(pid=p["pid"], family="typos", text=make_typos(p["problem"], rng)))
            records.append(dict(pid=p["pid"], family="_done", text=""))  # resume marker
        append_jsonl(OUT, records)
        print(f"chunk {start // args.chunk}: kept {len(candidates)} -> judged valid "
              f"{sum(r['family'] not in ('typos', '_done') for r in records)}")


def regenerate_no_solution(args) -> None:
    """Append one official-style no_solution variant per problem and retire the v1 ones."""
    from vllm import SamplingParams

    problems = read_jsonl(ROOT / "data/problems/problems.jsonl")[: args.limit]
    variants = read_jsonl(OUT)
    done = {v["pid"] for v in variants if v["family"] == "no_solution" and v.get("gen") == 2}
    todo = [p for p in problems if p["pid"] not in done]
    print(f"{len(todo)} problems to regenerate no_solution for ({len(done)} already done)")
    examples = "\n\n".join(f"Original: {o}\nEdited: {e}" for o, e in NO_SOLUTION_EXAMPLES)

    llm = make_llm(PERTURBER, max_model_len=24576)
    gen_params = SamplingParams(n=GENERATE["no_solution"], temperature=1.0, max_tokens=12000, seed=args.seed,
                                skip_special_tokens=False)
    judge_params = SamplingParams(n=1, temperature=0.0, max_tokens=8000, skip_special_tokens=False)

    for start in range(0, len(todo), args.chunk):
        chunk = todo[start : start + args.chunk]
        texts = [NO_SOLUTION_V2_TEMPLATE.format(examples=examples, problem=p["problem"]) for p in chunk]
        outputs = llm.generate(chat_prompts(llm, PERTURBER, texts, "high"), gen_params)
        candidates = []
        for p, out in zip(chunk, outputs):
            for o in out.outputs:
                v = parse_variant(o.text)
                if (v and v != p["problem"] and "<variant>" not in v and "assume" not in v.lower()
                        and len(p["problem"]) // 2 < len(v) < 2 * len(p["problem"]) + 200):
                    candidates.append(dict(pid=p["pid"], text=v))
        judge_texts = [NO_SOLUTION_V2_JUDGE_TEMPLATE.format(variant=c["text"]) for c in candidates]
        verdicts = llm.generate(chat_prompts(llm, PERTURBER, judge_texts, "high"), judge_params)
        records = []
        for c, out in zip(candidates, verdicts):
            final = out.outputs[0].text.rsplit(HARMONY_FINAL, 1)[-1].strip().splitlines()[-1:] or [""]
            if final[0].strip(" .*`").upper() == "UNSOLVABLE" and c["pid"] not in {r["pid"] for r in records}:
                records.append(dict(pid=c["pid"], family="no_solution", gen=2, text=c["text"]))
        append_jsonl(OUT, records)
        print(f"chunk {start // args.chunk}: {len(candidates)} candidates -> {len(records)}/{len(chunk)} problems kept")
    retire_v1_no_solution()


def retire_v1_no_solution() -> None:
    """List every v1 no_solution variant in retired.jsonl. vids are positional per pid (see
    sample.build_prompts), so variants are never removed from variants.jsonl."""
    retired = {(r["pid"], r["vid"]) for r in read_jsonl(RETIRED)}
    counters: dict[str, int] = {}
    new = []
    for v in read_jsonl(OUT):
        if v["family"] == "_done":
            continue
        i = counters.get(v["pid"], 0)
        counters[v["pid"]] = i + 1
        if v["family"] == "no_solution" and v.get("gen") != 2 and (v["pid"], f"v{i}") not in retired:
            new.append(dict(pid=v["pid"], vid=f"v{i}", reason="no_solution v1"))
    append_jsonl(RETIRED, new)
    print(f"retired {len(new)} v1 no_solution variants")


if __name__ == "__main__":
    main()
