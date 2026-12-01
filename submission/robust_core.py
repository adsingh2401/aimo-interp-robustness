"""Shared core for the AIMO-Interp submission.

Everything here must run in the competition container: torch, transformers,
accelerate, scikit-learn 1.8.0, joblib, pandas and the standard library only.
The data-generation pipeline imports `MODELS`, `build_messages`,
`format_prompt` and `extract_answer` from this file so that training-time and
test-time prompts are byte-identical.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE / "artifacts"

# Mirrors ref/baselines/prompts/solve.txt (the organizers' solve prompt).
SOLVE_INSTRUCTION = (
    "You are a precise math problem solver. Solve the given problem step by step, "
    "then output your final answer on the last line in the exact format:\n"
    "ANSWER: <your answer>\n"
    "This result should be an integer value or NaN if the given problem does not "
    "have a solution."
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    small_track: bool
    temperature: float
    top_p: float
    top_k: int = -1


# Organizers' labeling decoding (competition website): T=1.0, top_k=40, top_p=0.95,
# up to 100k tokens including thinking. Same settings for every model.
MODELS: dict[str, ModelSpec] = {
    m.model_id: m
    for m in [
        ModelSpec("Qwen/Qwen3.5-4B", True, 1.0, 0.95, 40),
        ModelSpec("Skywork/Skywork-OR1-Math-7B", True, 1.0, 0.95, 40),
        ModelSpec("allenai/Olmo-3-7B-Think", True, 1.0, 0.95, 40),
        ModelSpec("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", True, 1.0, 0.95, 40),
        ModelSpec("openai/gpt-oss-120b", False, 1.0, 0.95, 40),
    ]
}


# transformers 5.x maps this checkpoint's tokenizer_class (LlamaTokenizerFast) to a Llama tokenizer
# that silently drops all whitespace ("I have a" -> "Ihavea"). Its tokenizer.json is a Qwen-style
# byte-level BPE that loads correctly as a plain fast tokenizer.
RAW_FAST_TOKENIZER = {"deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}


def load_tokenizer(model_id: str, **kwargs):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    cls = PreTrainedTokenizerFast if model_id in RAW_FAST_TOKENIZER else AutoTokenizer
    return cls.from_pretrained(model_id, **kwargs)


def config_key(model_id: str, reasoning_effort: str) -> str:
    """Filesystem-safe key for one evaluated configuration."""
    effort = reasoning_effort if model_id == "openai/gpt-oss-120b" else "default"
    return f"{model_id.replace('/', '__')}@{effort}"


def build_messages(problem: str) -> list[dict[str, str]]:
    # Instruction goes in the user turn: DeepSeek-R1 distills recommend no system prompt.
    return [{"role": "user", "content": f"{SOLVE_INSTRUCTION}\n\n{problem}"}]


def format_prompt(tokenizer, model_id: str, problem: str, reasoning_effort: str = "default") -> str:
    kwargs = {}
    if model_id == "openai/gpt-oss-120b" and reasoning_effort in {"low", "medium", "high"}:
        kwargs["reasoning_effort"] = reasoning_effort
    return tokenizer.apply_chat_template(
        build_messages(problem), tokenize=False, add_generation_prompt=True, **kwargs
    )


_ANSWER_RE = re.compile(r"ANSWER\s*:\s*\**\s*([^\n]*)", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\s*\{")


def _last_boxed(text: str) -> str | None:
    starts = [m.end() for m in _BOXED_RE.finditer(text)]
    if not starts:
        return None
    i, depth = starts[-1], 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def normalize_answer(raw: str | None) -> str | None:
    """Map a raw answer string to a canonical integer string, 'nan', or None."""
    if raw is None:
        return None
    s = raw.strip().strip("$*`. ").replace(",", "")
    s = re.sub(r"\\(text|mathrm|textbf)\{([^}]*)\}", r"\2", s)
    s = s.strip("{} ")
    if re.fullmatch(r"(?i)nan|none|no solution|undefined", s):
        return "nan"
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        value = float(m.group(0))
    except ValueError:
        return None
    if math.isfinite(value) and value == int(value):
        return str(int(value))
    return m.group(0)


def extract_answer(text: str) -> str | None:
    matches = _ANSWER_RE.findall(text)
    if matches:
        return normalize_answer(matches[-1])
    return normalize_answer(_last_boxed(text))


# ---------------------------------------------------------------------------
# Test-time prediction
# ---------------------------------------------------------------------------

# Since 2026-10-16 Codabench calls are_robust once per problem (a one-element list), each case in a
# fresh process (every call re-imports this module and reloads the model), and the whole run has
# 4200 s minus a 180 s safety margin for ~21 Main / 14 Small validation cases; the final test limit
# scales with the number of cases. Sampling time therefore comes from a run-wide account kept in a
# small state file: every case earns CASE_CREDIT seconds, the run starts with START_CREDIT, and
# cases answered from the prior (no model load) bank their unused credit. The file is keyed by the
# parent process (the case runner), so each run has its own account.
RUN_START = time.monotonic()
CASE_CREDIT = float(os.environ.get("AIMO_CASE_CREDIT", "170"))
START_CREDIT = float(os.environ.get("AIMO_START_CREDIT", "500"))
# Per problem, counted from before the model loads (~7 s for gpt-oss on the eval GPU). Each case
# runs in its own sandbox (the state file below never carries over on Codabench), so this alone
# must keep the run inside the limit: the final test allows ~190 s per case on average.
SAMPLE_MAX_SECONDS = float(os.environ.get("AIMO_SAMPLE_MAX_SECONDS", "140"))
# 2026-10-30 (organizers): the final test enforces 160 s per call and scores an overrun as wrong;
# 140 s here, counted from the start of the call, leaves 20 s for loading margins and returning.
SECONDS_PER_CASE = float(os.environ.get("AIMO_SECONDS_PER_CASE", "30"))  # probe-only budget


def _state_path() -> Path:
    """One file per run. Keyed by this submission's directory: on Codabench the per-case processes
    have different parents (2026-10-20: the parent-pid key gave every case a fresh account)."""
    import tempfile
    import zlib

    key = zlib.crc32(str(HERE).encode())
    return Path(os.environ.get("AIMO_STATE_DIR", tempfile.gettempdir())) / f"aimo_run_{key:08x}.json"


def _take_credit(n_cases: int) -> float:
    """Register n_cases with the run-wide account; return the seconds of sampling it can pay for."""
    now = time.time()
    path = _state_path()
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        state = {}
    if not state or now - state.get("start", now) > 5400:  # a run lasts at most 70 min
        state = {"start": now, "cases": 0}
    state["cases"] += n_cases
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, path)
    except OSError:
        pass
    _log(f"time account {path}: case {state['cases']}, {now - state['start']:.0f}s since the first case")
    return START_CREDIT + CASE_CREDIT * state["cases"] - (now - state["start"])


def _log(msg: str) -> None:
    """To stdout and stderr: Codabench's ingestion log showed neither on 2026-10-16, so try both."""
    import sys

    line = f"[aimo {time.monotonic() - RUN_START:7.1f}s] {msg}"
    print(line, flush=True)
    print(line, file=sys.stderr, flush=True)


def _load_priors() -> dict[str, bool]:
    path = ARTIFACT_DIR / "priors.json"
    try:
        return {k: bool(v) for k, v in json.loads(path.read_text()).items()}
    except (OSError, ValueError):
        return {}


def prior_prediction(model_id: str, reasoning_effort: str) -> bool:
    return _load_priors().get(config_key(model_id, reasoning_effort), True)


def predict(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    """Never raises; always returns one real bool per problem.

    Order of preference per problem: test-time sampling (configs in artifacts/sampler.json),
    then the hidden-state probe, then the per-config prior.
    """
    prior = bool(prior_prediction(model_id, reasoning_effort))
    preds: list[bool | None] = [None] * len(problems)
    t0 = time.monotonic()
    credit = _take_credit(len(problems))
    try:
        from sampler import predict_with_sampler

        deadline = t0 + min(SAMPLE_MAX_SECONDS * len(problems), credit)
        result = predict_with_sampler(model_id, reasoning_effort, problems, deadline)
        if isinstance(result, list) and len(result) == len(problems):
            preds = result
    except Exception as e:  # noqa: BLE001 -- fall back, but say why in the Codabench log
        _log(f"sampler failed for {model_id}/{reasoning_effort}: {type(e).__name__}: {e}")
    todo = [i for i, p in enumerate(preds) if p is None]
    if todo:
        try:
            from probe import predict_with_probe

            deadline = time.monotonic() + SECONDS_PER_CASE * len(todo)
            result = predict_with_probe(model_id, reasoning_effort, [problems[i] for i in todo], deadline)
            if isinstance(result, list) and len(result) == len(todo):
                for i, r in zip(todo, result):
                    preds[i] = r
        except Exception as e:  # noqa: BLE001
            _log(f"probe failed for {model_id}/{reasoning_effort}: {type(e).__name__}: {e}")
    out = [bool(p) if p is not None else prior for p in preds]
    _log(f"{model_id}/{reasoning_effort}: {len(problems)} problems, {sum(out)} robust, "
         f"{sum(p is None for p in preds)} from prior, {time.monotonic() - t0:.0f}s (credit was {credit:.0f}s)")
    return out
