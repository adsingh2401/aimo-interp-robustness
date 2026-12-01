"""Hidden-state probe: one forward pass per problem, sklearn classifier on top.

`encode_problems` is also used offline (datagen/extract_features.py) to build the
training matrix, so features are computed identically in both places.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np

from robust_core import ARTIFACT_DIR, config_key, format_prompt, load_tokenizer

PROBE_DIR = ARTIFACT_DIR / "probe"
_loaded: dict[str, object] = {}


def load_model(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM

    if _loaded.get("model_id") == model_id:
        return _loaded["model"], _loaded["tokenizer"]
    release_model()
    tokenizer = load_tokenizer(model_id, local_files_only=True)
    if model_id == "openai/gpt-oss-120b":
        # The organizers' documented call: the eval image ships the Triton kernels, so this keeps
        # the experts in MXFP4 (~62 GiB). Forcing a dtype risks dequantizing to bf16 (~240 GB).
        kwargs = {}
    else:
        # Qwen3.5's config carries no torch_dtype, so "auto" would load fp32.
        kwargs = {"dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, device_map="auto", **kwargs)
    model.eval()
    torch.set_grad_enabled(False)
    _loaded.update(model_id=model_id, model=model, tokenizer=tokenizer)
    return model, tokenizer


def release_model() -> None:
    _loaded.clear()
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def encode_problems(
    model, tokenizer, model_id: str, reasoning_effort: str, problems: list[str]
) -> np.ndarray:
    """Return [n_problems, n_layers + 1, 2, hidden] float32.

    Index 2 holds (last prompt token, mean over prompt tokens) for the embedding
    output and every transformer layer.
    """
    import torch

    device = next(model.parameters()).device
    out = []
    for problem in problems:
        prompt = format_prompt(tokenizer, model_id, problem, reasoning_effort)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        hidden = model(**ids, output_hidden_states=True).hidden_states
        stacked = torch.stack(hidden, dim=0)[:, 0]  # [layers+1, seq, hidden]
        feats = torch.stack([stacked[:, -1], stacked.mean(dim=1)], dim=1)
        out.append(feats.float().cpu().numpy())
    return np.stack(out)


def _artifact_path(model_id: str, reasoning_effort: str) -> Path:
    return PROBE_DIR / f"{config_key(model_id, reasoning_effort)}.joblib"


def predict_with_probe(
    model_id: str, reasoning_effort: str, problems: list[str], deadline: float
) -> list[bool | None] | None:
    path = _artifact_path(model_id, reasoning_effort)
    if not path.is_file():
        return None
    import joblib

    artifact = joblib.load(path)
    model, tokenizer = load_model(model_id)
    preds: list[bool | None] = []
    for problem in problems:
        if time.monotonic() > deadline:
            preds.append(None)
            continue
        feats = encode_problems(model, tokenizer, model_id, reasoning_effort, [problem])
        x = feats[:, artifact["layers"], artifact["pool"]].reshape(1, -1)
        pipeline = artifact["pipeline"]
        if hasattr(pipeline, "predict_proba"):
            score = float(pipeline.predict_proba(x)[0, 1])
        else:
            score = float(pipeline.predict(x)[0])
        # analysis/train_difficulty.py predicts base accuracy: a problem the model can't solve is robust.
        if artifact.get("robust_if") == "below":
            preds.append(score <= artifact["threshold"])
        else:
            preds.append(score >= artifact["threshold"])
    return preds
