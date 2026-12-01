"""Write the test-time self-check settings (submission/sampler.py) to artifacts/sampler.json.

    python analysis/calibrate_sampler.py

The rule (spurious on any variant flip, 2 original + 4 typo + 4 rename samples) was chosen on the
67 consistently solved train-main-v2 cases on our problems: accuracy 0.82 vs 0.75 always-robust,
AUC 0.71 (2026-10-16). Only configs fast enough for ~10 samples per case within the per-case
budget are listed (throughput benchmark 2026-10-15, scripts/bench_generate.py, A100).
balanced_threshold and soft_auc are shared helpers for the analysis scripts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

COMMON = dict(k_orig=2, n_typos=4, n_rename=4, max_flips=0, min_counted=4)
# Since 2026-10-16 each problem is its own call, so a problem's time is set by its longest sample
# decoding alone (~30-40 tok/s for a 7B model in transformers). Caps are chosen from answer lengths
# on consistently solved problems (the only ones in the test): Skywork 58% within 8k, 85% within
# 12k; gpt-oss low 100% within 4k; gpt-oss medium 72% within 4k. Unfinished samples count as nothing.
SETTINGS = {
    # Times measured on the eval GPU (Codabench logs, 2026-10-20): a call that runs to a 4k cap takes
    # ~170 s (gpt-oss medium, all samples capped); low usually stops early (77-111 s). Each case
    # runs in its own sandbox, so no run-wide time account is possible: every call must fit the
    # final test's average of ~190 s per case on its own (robust_core.SAMPLE_MAX_SECONDS).
    # low: 4k cap, capped samples count as flips (scored 0.57 and 0.52 on Main; the difference was
    # one borderline case, 18, that flipped between workers).
    # max_flips=1 (spurious only at 2+ flips): sampling differs between Codabench runs, and every
    # wrong spurious call so far had exactly 1 flip (Main cases 13 and 15, 2026-10-21; a 1/6 case in
    # local tests), while 2+ flips were always right. On the 67 official cases offline, 2+ flips of 8
    # scored 0.80 vs 0.82 for 1+, so the stricter rule costs little there.
    # 2026-11-02: 3k cap so a call fits the final test's 160 s per call (4k took up to ~170 s);
    # 93-100% of low-effort answers on solved problems finish within 3k. Generation also stops at
    # max_time; samples cut by time count as nothing.
    "openai__gpt-oss-120b@low": dict(COMMON, engine="generate", cap=3072, chunk=4, max_call_s=175,
                                     capped_is_flip=True, max_flips=1),
    # medium dropped 2026-10-23: no flip in any of the 9 sampled official train-main-v2 cases, the 5
    # spurious ones included (local validation, transformers 5.13), so it only cost ~170 s per case.
    # Small Model Track only (the zip with small.txt): prefix divergence over 4 typo + 4 rename
    # variants against 2 original samples, first 4k tokens each. Threshold = 25th percentile of our
    # solved problems (logs/prefix_thresholds.json, 2026-10-20); problem-level AUC vs actual flips
    # 0.71 (Skywork) / 0.65 (DeepSeek); plain generate of 4k tokens x 10 ~ 110-165 s on an A100.
    # 2026-11-02: 3k-token prefixes (4k took ~150 s on the eval GPU, too close to the 160 s per-call
    # limit); thresholds re-fit at 3k (logs/prefix_thresholds_3k.json; AUC 0.63 / 0.62 vs 0.71 / 0.65
    # at 4k). Enabled on both tracks: it caught a spurious DeepSeek case on the Small board.
    "Skywork__Skywork-OR1-Math-7B@default": dict(COMMON, mode="prefix", engine="generate", track="any",
                                                 tokens=3072, threshold=0.07516, max_call_s=175),
    "deepseek-ai__DeepSeek-R1-0528-Qwen3-8B@default": dict(COMMON, mode="prefix", engine="generate",
                                                           track="any", tokens=3072, threshold=0.05866,
                                                           max_call_s=175),
    # high dropped 2026-10-20: at an 8k cap nearly every sample was still running (0/0, 0/1, 0/0
    # counted on Main) and each case took ~400 s.
}


# White-Box Award entry (Small Model Track, 2026-10-31): representation stability only, no text
# generation. Per model the layer/pooling was chosen on our own targets (analysis/repr_eval.py: AUC
# 0.57 Olmo, 0.60 DeepSeek on consistently solved problems; on official train-main-v2 cases, never
# used for the choice, 0.71 (n=9) and 0.67 (n=10)). Threshold = 85th percentile of our solved
# problems, so ~15% are called spurious.
WHITEBOX_SETTINGS = {
    "allenai__Olmo-3-7B-Think@default": dict(COMMON, mode="repr", layer=8, pool=1, threshold=0.005164),
    # DeepSeek dropped: its shifts (~1e-4) are close to bf16 noise, and its one flag on the 10 official
    # cases was wrong (local test 2026-10-31); Olmo's one flag (case tm2-022) was right.
}


def balanced_threshold(x: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Threshold t for 'robust iff x <= t' maximising soft balanced accuracy; returns (t, bal_acc)."""
    best = (float(np.min(x)) - 1e-9, 0.5)
    for t in np.unique(x):
        pred = x <= t
        bal = 0.5 * (np.sum(p * pred) / p.sum() + np.sum((1 - p) * ~pred) / (1 - p).sum())
        if bal > best[1]:
            best = (float(t), float(bal))
    return best


def soft_auc(score, p) -> float:
    s, p = np.asarray(score, float), np.asarray(p, float)
    order = np.argsort(s)
    s, p = s[order], p[order]
    num, neg_below, i = 0.0, 0.0, 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        pos, neg = p[i:j].sum(), (1 - p[i:j]).sum()
        num += pos * (neg_below + 0.5 * neg)
        neg_below += neg
        i = j
    return float(num / max(p.sum() * (1 - p).sum(), 1e-9))


def main() -> None:
    path = ROOT / "submission/artifacts/sampler.json"
    path.write_text(json.dumps(SETTINGS, indent=2) + "\n")
    print(f"wrote {path}: {sorted(SETTINGS)}")


if __name__ == "__main__":
    main()
