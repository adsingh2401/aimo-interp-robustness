"""Test-time self-check: does the model's answer survive small perturbations of the problem?

Organizers (2026-10-16): test cases only include problems the model solves consistently, and the
labels are about generic-family drops. So per problem we sample the model on the original
(k_orig samples) and on mechanical variants (submission/variants.py: typos and renamed letters),
and call it spurious when variant answers flip away from the majority answer. On the 67
consistently solved train-main-v2 cases on our problems, this rule with 4 typos + 4 renames
(one sample each) scores 0.82 against 0.75 for always-robust (AUC 0.71).

- engine "batch": continuous batching (Skywork); stops at the deadline.
- engine "generate": model.generate, several problems per call (gpt-oss: its attention sinks
  need Hopper flash-attn for continuous batching).
A sample cut off by the deadline counts as nothing. One that hits the token cap counts as a flip
only for configs with capped_is_flip (gpt-oss low); elsewhere it counts as nothing, since long
answers are normal there.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter

from robust_core import ARTIFACT_DIR, MODELS, config_key, extract_answer, format_prompt

HARMONY_FINAL = "<|channel|>final<|message|>"
_SPECIAL = re.compile(r"<\|[^|<>\s]{1,40}\|>|<｜[^｜<>]{1,40}｜>")


def final_answer(text: str) -> str | None:
    """Parse only the final response (mirrors datagen/answers.py, which produced the labels)."""
    if HARMONY_FINAL in text:
        text = text.rsplit(HARMONY_FINAL, 1)[1]
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return extract_answer(_SPECIAL.sub("\n", text))


def load_settings() -> dict[str, dict]:
    """Settings per config; entries marked track="small" apply only to the Small Model Track zip
    (the one that ships small.txt)."""
    try:
        settings = json.loads((ARTIFACT_DIR / "sampler.json").read_text())
    except (OSError, ValueError):
        return {}
    small = (ARTIFACT_DIR.parent / "small.txt").exists()
    return {k: v for k, v in settings.items() if v.get("track", "any") in ("any", "small" if small else "main")}


# Prefix mode (small models, whose complete answers are too long to sample per problem): compare
# the first `tokens` tokens of each variant's reasoning with the original's. Mirrors
# analysis/early_divergence.py exactly (same tokenization, ~4 characters per token).
_WORD = re.compile(r"[A-Za-z]+|\d+")


def _trigrams(text: str) -> set:
    w = _WORD.findall(text.lower())
    return {tuple(w[i : i + 3]) for i in range(len(w) - 2)}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def prefix_divergence(orig_texts: list[str], variant_texts: list[str], tokens: int) -> float:
    """Lowest, over variants, of the best word-trigram overlap with an original's prefix."""
    chars = 4 * tokens
    originals = [_trigrams(t[:chars]) for t in orig_texts]
    return min(max(_jaccard(_trigrams(v[:chars]), o) for o in originals) for v in variant_texts)


UNFINISHED = object()  # sample cut off by the deadline: no information
CAPPED = object()  # sample hit the token cap: a flip if the config says capped_is_flip, else no information


def flip_count(orig: list, variants: list, capped_is_flip: bool = False) -> tuple[int, int]:
    """(flips, counted) for one problem; majority over all finished, answered samples.

    capped_is_flip: for gpt-oss low (answers ~1.3k tokens) a sample still running at the 4k cap is
    itself a sign of trouble; counting it as a flip caught a spurious case on the Main board that
    ignoring it missed (0.57 vs 0.52, 2026-10-20). Longer-answer configs ignore capped samples."""
    answered = [a for a in orig + variants if a is not UNFINISHED and a is not CAPPED and a is not None]
    counts = Counter(answered)
    if not counts:
        return 0, 0
    majority = counts.most_common(1)[0][0]
    counted = [a for a in variants if a is not UNFINISHED and (capped_is_flip or a is not CAPPED)]
    return sum(a is CAPPED or a != majority for a in counted), len(counted)


def _log(msg: str) -> None:
    print(f"[sampler] {msg}", flush=True)
    print(f"[sampler] {msg}", file=sys.stderr, flush=True)


def _eos_ids(model, tok) -> list[int]:
    eos = getattr(model.generation_config, "eos_token_id", None)
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    ids.discard(None)
    return sorted(ids)


def _config(model, tok, model_id: str, cap: int):
    from transformers import GenerationConfig

    spec = MODELS[model_id]
    eos = _eos_ids(model, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    cfg = GenerationConfig(do_sample=True, temperature=spec.temperature, top_p=spec.top_p, top_k=spec.top_k,
                           max_new_tokens=cap, eos_token_id=eos, pad_token_id=pad)
    return cfg, eos, pad


def _answers(tok, rows: list[list[int] | None], eos: list[int], cap: int | None = None) -> list:
    """Per sample: UNFINISHED if cut by the deadline or by max_time (no end token, shorter than the
    cap), CAPPED at the token cap, None if unparseable, else the answer."""
    out = []
    for row in rows:
        if row is None:
            out.append(UNFINISHED)
            continue
        end = next((i for i, t in enumerate(row) if t in eos), None)
        if end is None:
            out.append(CAPPED if cap is None or len(row) >= cap else UNFINISHED)
        else:
            out.append(final_answer(tok.decode(row[: end + 1], skip_special_tokens=False)))
    return out


def _generate_batch(model, tok, model_id: str, requests: list[list[int]], cap: int,
                    deadline: float) -> tuple[list[list[int] | None], int]:
    """Continuous batching, one sample per request, stopped at the deadline.

    Same loop as GenerationMixin.generate_batch (transformers 5.13), plus the deadline: a single
    generate_batch call cannot be interrupted, which let one call run 2357 s on 2026-10-15.
    Returns token rows in request order (None where unfinished) and the number finished.
    """
    import torch
    from transformers.generation.continuous_batching.utils import WorkloadHints

    cfg, _, _ = _config(model, tok, model_id, cap)
    torch.manual_seed(0)
    hints = WorkloadHints(max_prompt_length=max(len(r) for r in requests), max_generated_length=cap,
                          num_requests=len(requests))
    rows: dict[str, list[int]] = {}
    with model.continuous_batching_context_manager(generation_config=cfg, block=True, timeout=5,
                                                   persistent_manager=False, warmup=True,
                                                   workload_hints=hints) as manager:
        ids = manager.add_requests(inputs=requests, max_new_tokens=cap)
        while len(rows) < len(ids) and time.monotonic() < deadline:
            result = manager.get_result(timeout=1)
            if result is not None and result.is_finished():
                rows[result.request_id] = list(result.generated_tokens)
            elif result is None and not manager.is_running():
                _log("continuous batching thread stopped unexpectedly")
                break
    return [rows.get(i) for i in ids], len(rows)


def _generate(model, tok, model_id: str, prompts: list[list[int]], cap: int, seed: int,
              max_time: float | None = None) -> list[list[int]]:
    """Plain model.generate, one sample per prompt, all prompts in one left-padded call. max_time
    (seconds) stops generation early: the final test scores a call over 160 s as wrong (2026-10-30)."""
    import torch

    cfg, _, pad = _config(model, tok, model_id, cap)
    if max_time is not None:
        cfg.max_time = max_time
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    width = max(len(p) for p in prompts)
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    out = model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg)
    return [r.tolist() for r in out[:, width:]]


def predict_with_sampler(model_id: str, reasoning_effort: str, problems: list[str],
                         deadline: float) -> list[bool | None] | None:
    """Per problem: robust iff variant flips <= max_flips; None when too few samples finished."""
    s = load_settings().get(config_key(model_id, reasoning_effort))
    if not s:
        return None
    from probe import load_model
    from variants import self_check_variants

    model, tok = load_model(model_id)
    eos = _eos_ids(model, tok)
    k_orig, cap, max_flips = int(s["k_orig"]), int(s.get("cap", s.get("tokens", 0))), int(s["max_flips"])
    encode = lambda text: tok.encode(format_prompt(tok, model_id, text, reasoning_effort), add_special_tokens=False)  # noqa: E731
    per_problem = []  # (original prompt ids, variant prompt ids) per problem
    for p in problems:
        variants = self_check_variants(p, int(s["n_typos"]), int(s["n_rename"]))
        per_problem.append(([encode(p)] * k_orig, [encode(v) for v in variants]))
    tag = f"{model_id}/{reasoning_effort}"
    t0 = time.monotonic()
    if s.get("mode") == "prefix":
        return _predict_prefix(model, tok, model_id, per_problem, s, deadline, tag)
    if s.get("mode") == "repr":
        return _predict_repr(model, tok, model_id, reasoning_effort, problems, s, tag)
    answers: list[tuple[list, list] | None] = [None] * len(problems)
    if s["engine"] == "batch":
        requests = [r for o, v in per_problem for r in o + v]
        rows, finished = _generate_batch(model, tok, model_id, requests, cap, deadline)
        flat = _answers(tok, rows, eos)
        i = 0
        for j, (o, v) in enumerate(per_problem):
            answers[j] = (flat[i : i + len(o)], flat[i + len(o) : i + len(o) + len(v)])
            i += len(o) + len(v)
        _log(f"{tag}: {finished}/{len(rows)} samples finished in {time.monotonic() - t0:.0f}s")
    else:
        # A generate call takes about cap / decoding speed whatever the batch, so a chunk only
        # starts when that worst case still fits before the deadline.
        j = 0
        while j < len(problems):
            max_time = deadline - time.monotonic() - 3
            if max_time < float(s.get("min_call_s", 20)):
                _log(f"{tag}: out of time after {j}/{len(problems)} problems")
                break
            chunk = per_problem[j : j + int(s["chunk"])]
            t = time.monotonic()
            rows = _generate(model, tok, model_id, [r for o, v in chunk for r in o + v], cap, seed=j, max_time=max_time)
            flat = _answers(tok, rows, eos, cap)
            i = 0
            for o, v in chunk:
                answers[j] = (flat[i : i + len(o)], flat[i + len(o) : i + len(o) + len(v)])
                i += len(o) + len(v)
                j += 1
            _log(f"{tag}: {len(chunk)} problems in {time.monotonic() - t:.0f}s")
    preds: list[bool | None] = [None] * len(problems)
    summary = []
    for j, a in enumerate(answers):
        if a is None:
            continue
        flips, counted = flip_count(*a, capped_is_flip=bool(s.get("capped_is_flip", False)))
        if counted >= int(s["min_counted"]):
            preds[j] = flips <= max_flips
        summary.append(f"{flips}/{counted}")
    _log(f"{tag}: flips per problem {summary}")
    return preds


def _predict_prefix(model, tok, model_id: str, per_problem, s: dict, deadline: float, tag: str) -> list[bool | None]:
    """Prefix mode: generate `tokens` tokens per sample and call the problem spurious when its least
    similar variant falls below the calibrated overlap threshold (25th percentile of our solved
    problems, analysis/early_divergence_problem.py)."""
    tokens, threshold = int(s["tokens"]), float(s["threshold"])
    preds: list[bool | None] = [None] * len(per_problem)
    for j, (o, v) in enumerate(per_problem):
        max_time = deadline - time.monotonic() - 3
        if max_time < float(s.get("min_call_s", 20)):
            _log(f"{tag}: out of time after {j}/{len(per_problem)} problems")
            break
        t = time.monotonic()
        eos = set(_eos_ids(model, tok))
        rows = _generate(model, tok, model_id, o + v, tokens, seed=j, max_time=max_time)
        if any(len(r) < tokens and not any(x in eos for x in r) for r in rows):
            # stopped by max_time before the calibrated prefix length: no verdict, use the prior
            _log(f"{tag}: prefix stopped by the time limit after {time.monotonic() - t:.0f}s; using the prior")
            continue
        # cut at the end token: generate pads finished samples, which would add identical trigrams
        rows = [r[: next((i for i, t in enumerate(r) if t in eos), len(r))] for r in rows]
        texts = [tok.decode(r, skip_special_tokens=False) for r in rows]
        score = prefix_divergence(texts[: len(o)], texts[len(o) :], tokens)
        preds[j] = score >= threshold
        _log(f"{tag}: prefix divergence {score:.4f} (threshold {threshold:.4f}) in {time.monotonic() - t:.0f}s")
    return preds


def _predict_repr(model, tok, model_id: str, reasoning_effort: str, problems: list[str], s: dict,
                  tag: str) -> list[bool | None]:
    """White-box mode: one forward pass on the original and on each variant; the case is spurious when
    the hidden state moves more than the calibrated threshold (85th percentile of our consistently
    solved problems, analysis/repr_stability.py and analysis/repr_eval.py). Feature: the largest
    cosine distance over the variants, at one layer, of the mean over prompt tokens (pool=1) or the
    last prompt token (pool=0). No text is generated."""
    import torch
    from variants import self_check_variants

    layer, pool, threshold = int(s["layer"]), int(s["pool"]), float(s["threshold"])
    device = next(model.parameters()).device
    preds: list[bool | None] = []
    for problem in problems:
        reps = []
        for text in [problem] + self_check_variants(problem, int(s["n_typos"]), int(s["n_rename"])):
            ids = tok(format_prompt(tok, model_id, text, reasoning_effort), return_tensors="pt",
                      add_special_tokens=False).to(device)
            with torch.no_grad():
                h = model(**ids, output_hidden_states=True).hidden_states[layer][0].float()
            reps.append(h.mean(0) if pool == 1 else h[-1])
        orig = reps[0]
        dist = max(float(1 - torch.nn.functional.cosine_similarity(orig, r, dim=0)) for r in reps[1:])
        preds.append(dist <= threshold)
        _log(f"{tag}: representation shift {dist:.6f} (threshold {threshold:.6f})")
    return preds
