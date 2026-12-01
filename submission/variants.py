"""Answer-preserving variants of a problem, made without any model (for the test-time self-check).

- typos: identical to datagen/perturb.py make_typos, which made the typos family of our data.
- rename: renames single-letter variables inside math ($...$, \\(...\\), \\[...\\]) consistently.
  Our data's rename family was written by gpt-oss; this is a stricter, mechanical version: a letter
  is renamed only if it never appears on its own in the plain text (so "for some integer n" keeps
  n), and it maps only to letters that appear nowhere as a standalone letter in the problem.
"""

from __future__ import annotations

import random
import re
import zlib

_MATH = re.compile(r"(\$\$.*?\$\$|\$.*?\$|\\\[.*?\\\]|\\\(.*?\\\))", re.DOTALL)  # as in datagen/perturb.py
_ENV = r"(?:equation|align|aligned|gather|multline|eqnarray)\*?"
_MATH_RENAME = re.compile(
    r"(\$\$.*?\$\$|\$.*?\$|\\\[.*?\\\]|\\\(.*?\\\)|\\begin\{" + _ENV + r"\}.*?\\end\{" + _ENV + r"\})", re.DOTALL)
_KEEP = set("eiIdD")  # Euler's e, the imaginary unit, differentials; d/D also common for "digit"
_LOWER = "abcfghjkmnpqrstuvwxyz"  # targets: no e/i/d, and no l/o (look like 1/0)
_UPPER = "ABCEFGHJKLMNPQRSTUVWXYZ"  # no D/I/O


def make_typos(problem: str, rng: random.Random, rate: float = 0.08) -> str:
    """Swap/drop letters in plain-text words; never touch $...$ math or numbers."""
    parts = _MATH.split(problem)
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


# Inside math, these are copied verbatim: command names (\\frac) and the arguments of text-like
# commands (\\mathbb{Z} is the integers; renaming it would change the problem).
_VERBATIM = re.compile(
    r"\\(?:mathbb|mathcal|mathfrak|mathrm|mathbf|mathsf|mathit|text|textbf|textit|textrm|operatorname|"
    r"begin|end|label|ref)\s*\{[^{}]*\}|\\[A-Za-z]+"
)
_RUN = re.compile(r"[A-Za-z]+")
_FUNCS = {"gcd", "lcm", "mod", "max", "min", "log", "ln", "sin", "cos", "tan", "deg", "det", "lim", "exp",
          "and", "or", "if", "for", "where", "with"}


def _math_tokens(segment: str):
    """Yield (text, renamable) pieces of one math segment."""
    pos = 0
    while pos < len(segment):
        m = _VERBATIM.match(segment, pos)
        if m:
            yield m.group(0), False
            pos = m.end()
            continue
        m = _RUN.match(segment, pos)
        if m:
            run = m.group(0)
            if run.islower() and run in _FUNCS:
                yield run, False
            else:
                for ch in run:  # "ABC" is three points, "mn" is m times n
                    yield ch, True
            pos = m.end()
            continue
        yield segment[pos], False
        pos += 1


def _text_letters(text: str) -> set[str]:
    """Letters used as names in plain text: standalone letters and short all-caps runs ("ABC")."""
    out = set()
    for m in _RUN.finditer(text):
        w = m.group(0)
        if len(w) == 1 or (w.isupper() and len(w) <= 4):
            out |= set(w)
    return out


def rename_letters(problem: str, rng: random.Random) -> str | None:
    """Consistently rename math variables and point names; None if there is nothing safe to rename."""
    if "[asy]" in problem:  # diagram code names the same points outside math
        return None
    parts = _MATH_RENAME.split(problem)
    in_math = {t for i, p in enumerate(parts) if i % 2 == 1 for t, ok in _math_tokens(p) if ok}
    in_text = set().union(*(_text_letters(p) for i, p in enumerate(parts) if i % 2 == 0))
    # Targets must not already name anything: math letters, text names, or command arguments (\\mathbb{Z}).
    taken = in_math | in_text | _KEEP | {c for i, p in enumerate(parts) if i % 2 == 1
                                         for t, ok in _math_tokens(p) if not ok and t.startswith("\\")
                                         for c in re.sub(r"^\\[A-Za-z]+", "", t) if c.isalpha()}
    renamable = sorted(in_math - in_text - _KEEP)
    mapping: dict[str, str] = {}
    for c in renamable:
        pool = [x for x in (_LOWER if c.islower() else _UPPER) if x not in taken and x not in mapping.values()]
        if pool:
            mapping[c] = rng.choice(pool)
    if not mapping:
        return None
    out = []
    for i, p in enumerate(parts):
        out.append("".join(mapping.get(t, t) if ok else t for t, ok in _math_tokens(p)) if i % 2 == 1 else p)
    return "".join(out)


def self_check_variants(problem: str, n_typos: int = 4, n_rename: int = 4) -> list[str]:
    """Deterministic variants: n_typos typo versions, then up to n_rename renames (topped up with
    more typo versions when the problem has nothing safe to rename)."""
    seed = zlib.crc32(problem.encode())
    out = [make_typos(problem, random.Random(seed + j)) for j in range(n_typos)]
    for j in range(n_rename):
        v = rename_letters(problem, random.Random(seed + 1000 + j))
        out.append(v if v is not None else make_typos(problem, random.Random(seed + 2000 + j)))
    return out
