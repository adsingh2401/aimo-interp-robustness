"""Parser tests for answer extraction (datagen/answers.py, submission/robust_core.py).

    python tests/test_answers.py      # or: pytest tests/
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "submission"))
from answers import answer_of  # noqa: E402
from robust_core import extract_answer, normalize_answer  # noqa: E402


def test_normalize() -> None:
    assert normalize_answer("42") == "42"
    assert normalize_answer(" $1,024$. ") == "1024"
    assert normalize_answer(r"\text{NaN}") == "nan"
    assert normalize_answer("no solution") == "nan"
    assert normalize_answer("none of these") is None
    assert normalize_answer(None) is None


def test_last_answer_line_wins() -> None:
    assert extract_answer("try ANSWER: 3\nso\nANSWER: 7") == "7"
    assert extract_answer(r"the result is \boxed{12}") == "12"


def test_gpt_oss_final_channel() -> None:
    # Reasoning and final message share a line when special tokens are kept (report, Section 2).
    trace = ('...so the answer is "ANSWER: NaN".<|end|><|start|>assistant<|channel|>final<|message|>'
             "ANSWER: NaN<|return|>")
    assert answer_of(trace) == "nan"
    assert extract_answer(trace) != "nan"  # the naive parser misses it


def test_think_tags() -> None:
    assert answer_of("<think>maybe ANSWER: 5</think>\nANSWER: 6") == "6"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
