"""Thin vLLM wrapper shared by the data-generation scripts (A100 box only)."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
from robust_core import MODELS, RAW_FAST_TOKENIZER, format_prompt  # noqa: E402,F401


def tokenizer_path(model_id: str) -> str:
    """vLLM loads tokenizers via AutoTokenizer, which garbles RAW_FAST_TOKENIZER models (see
    robust_core); point it at a copy whose config asks for a plain fast tokenizer instead."""
    if model_id not in RAW_FAST_TOKENIZER:
        return model_id
    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(model_id, local_files_only=True))
    dst = ROOT / "data/tokenizers" / model_id.replace("/", "__")
    if not (dst / "tokenizer_config.json").exists():
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("tokenizer.json", "special_tokens_map.json", "chat_template.jinja", "config.json"):
            if (src / name).exists():
                shutil.copy(src / name, dst / name)
        cfg = json.loads((src / "tokenizer_config.json").read_text())
        cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        tmp = dst / f"tokenizer_config.json.{os.getpid()}"
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
        tmp.rename(dst / "tokenizer_config.json")
    return str(dst)


def make_llm(model_id: str, max_model_len: int = 32768, gpu_mem: float | None = None):
    from vllm import LLM

    return LLM(
        model=model_id,
        tokenizer=tokenizer_path(model_id),
        max_model_len=max_model_len,
        # gpt-oss-120b weights take ~65 GB; 0.90 left only 2.7 GB of KV cache.
        gpu_memory_utilization=gpu_mem or (0.95 if model_id == "openai/gpt-oss-120b" else 0.90),
        tensor_parallel_size=1,
        enable_prefix_caching=True,
        seed=0,
    )


def chat_prompts(llm, model_id: str, user_texts: list[str], reasoning_effort: str = "default") -> list[str]:
    """Format raw user messages (not the solve prompt) with the model's chat template."""
    tok = llm.get_tokenizer()
    kwargs = {"reasoning_effort": reasoning_effort} if model_id == "openai/gpt-oss-120b" else {}
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, **kwargs
        )
        for t in user_texts
    ]


def solve_prompts(llm, model_id: str, problems: list[str], reasoning_effort: str = "default") -> list:
    """Token prompts: the chat template already holds BOS and other special tokens, so encode
    without adding more (a string prompt would get a second BOS on some tokenizers)."""
    from vllm.inputs import TokensPrompt

    tok = llm.get_tokenizer()
    return [
        TokensPrompt(prompt_token_ids=tok.encode(format_prompt(tok, model_id, p, reasoning_effort), add_special_tokens=False))
        for p in problems
    ]


def seed_for(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def sampling(model_id: str, n: int, max_tokens: int, seed: int = 0, temperature: float | None = None):
    from vllm import SamplingParams

    spec = MODELS.get(model_id)
    return SamplingParams(
        n=n,
        temperature=temperature if temperature is not None else (spec.temperature if spec else 1.0),
        top_p=spec.top_p if spec else 1.0,
        top_k=spec.top_k if spec else -1,
        max_tokens=max_tokens,
        seed=seed,
    )


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_traces(path: Path) -> dict[tuple[str, str], list[str]]:
    """(pid, vid) -> sample texts. Pre-2026-10-09 files hold originals only, without a vid.
    A crash mid-append leaves a cut-off gzip member at the end; keep everything before it."""
    traces: dict[tuple[str, str], list[str]] = {}
    if not path.exists():
        return traces
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    break
                traces[(r["pid"], r.get("vid", "o"))] = r["texts"]
    except (EOFError, gzip.BadGzipFile):
        pass
    return traces


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
