"""Controls requested in review, computed from the saved samples (no new generation).

    python analysis/reviewer_controls.py

1. Cap hits after the 64k continuation: per config, samples still capped (the official cap is 100k).
2. Unperturbed resampling control for the self-check. On consistently solved problems (base accuracy
   >= 0.875 over the 8 original samples), the rule is applied twice: to 2 original samples plus 6
   typo/rename variant samples (perturbed), and to 2 original samples plus 6 further original samples
   (control, no perturbation). If the control flags as often as the perturbed check, the flags come
   from sampling and truncation, not from the perturbations.
   Each arm is scored at a 3k and a 4k token cap (a sample longer than the cap is "capped"), with
   capped samples counted as flips (as submitted) or left out.
3. Majority-reference failures: cases where the two original samples agree on A but the pooled
   majority is a different answer, so variant answers that all differ from A count as no flips.
4. Section 3's base-accuracy signal: AUC of low base accuracy, and of low majority-answer share among the
   8 full-length original samples (no reference answer), against the validation-style target p_all.
5. Answer lengths (Section 5): median completion tokens of original samples on consistently solved
   problems, and the share that finish within 3k tokens.
Our datagen renames were written by gpt-oss, not by the submission's mechanical renamer, and the
datagen samples use a 24k first-pass cap with continuation, so this approximates the submitted check.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT / "analysis"))
import robust_core  # noqa: E402
from calibrate_sampler import soft_auc  # noqa: E402
from label import load_samples, reference_answers  # noqa: E402
from sample import build_prompts  # noqa: E402

N_VAR, MIN_FLIPS, MIN_BASE = 6, 2, 0.875
CAPS = [3072, 4096, 10**9]  # the last is no cap beyond datagen's (as in Section 4's AUC)


def name(cap: int) -> str:
    return "full" if cap > 10**6 else f"{cap // 1024}k"


def check(orig, var, cap, capped_is_flip):
    """Self-check rule on (answer, ntoks, truncated) samples; returns (flips, counted, flagged, pooled majority)."""
    def done(s):
        return not s[2] and s[1] < cap and s[0] is not None
    votes = Counter(s[0] for s in orig + var if done(s))
    if not votes:
        return 0, 0, False, None
    major = votes.most_common(1)[0][0]
    flips = counted = 0
    for s in var:
        if done(s):
            flips, counted = flips + (s[0] != major), counted + 1
        elif capped_is_flip:
            flips, counted = flips + 1, counted + 1
    return flips, counted, flips >= MIN_FLIPS, major


def main() -> None:
    rng = np.random.default_rng(0)
    refs = reference_answers()
    active = {(it["pid"], it["vid"]) for it in build_prompts(None)}
    official = pd.DataFrame(json.load(open(ROOT / "data/raw/train-main-v2.labels.json")))
    official["config"] = [robust_core.config_key(m, e) for m, e in zip(official.model_id, official.effort)]
    official = official[official.is_robust.notna()]

    print("1. samples still capped after continuation (all families)")
    rows, off_rows = [], []
    for path in sorted((ROOT / "data/samples").glob("*.jsonl")):
        recs = [r for r in load_samples(path) if (r["pid"], r["vid"]) in active]
        trunc = [t for r in recs for t in r["truncated"]]
        long_cap = [t and n >= 60000 for r in recs for t, n in zip(r["truncated"], r["ntoks"])]
        print(f"   {path.stem:46s} samples {len(trunc):6d}  capped {sum(trunc):5d} ({np.mean(trunc):.1%}), "
              f"of which at the long cap {sum(long_cap):5d}")

        fams = defaultdict(lambda: defaultdict(list))
        for r in recs:
            if r["pid"] in refs:
                fams[r["pid"]][r["family"]] += list(zip(r["answers"], r["ntoks"], r["truncated"]))
        for pid, f in fams.items():
            o = f.get("original", [])
            var = f.get("typos", []) + f.get("rename", [])
            if len(o) < 8 or len(var) < N_VAR:
                continue
            base = np.mean([a == refs[pid] and not t for a, _, t in o])
            if base < MIN_BASE:
                continue
            var = [var[i] for i in rng.permutation(len(var))[:N_VAR]]
            row = dict(config=path.stem, pid=pid)
            for cap in CAPS:
                for cif in (True, False):
                    tag = f"{name(cap)}_{'flip' if cif else 'skip'}"
                    fp, np_, flag_p, major = check(o[:2], var, cap, cif)
                    fc, nc, flag_c, _ = check(o[:2], o[2:], cap, cif)
                    row |= {f"p_rate_{tag}": fp / np_ if np_ else np.nan, f"p_flag_{tag}": flag_p,
                            f"c_rate_{tag}": fc / nc if nc else np.nan, f"c_flag_{tag}": flag_c}
                    if cap == CAPS[0] and cif:
                        oa = [a for a, n, t in o[:2] if not t and n < cap]
                        row["major_fail"] = len(oa) == 2 and oa[0] == oa[1] and major is not None and major != oa[0]
            rows.append(row)
    d = pd.DataFrame(rows)

    print(f"\n2. self-check on consistently solved problems: 2 originals + {N_VAR} samples, flagged if >= {MIN_FLIPS} flips")
    for tag in [f"{name(c)}_{m}" for c in CAPS for m in ("flip", "skip")]:
        print(f"   cap {tag.replace('_', ', capped=')}")
        for cfg, g in d.groupby("config"):
            print(f"     {cfg:46s} n={len(g):4d}  flip rate perturbed {g[f'p_rate_{tag}'].mean():.3f} "
                  f"control {g[f'c_rate_{tag}'].mean():.3f} | flagged perturbed {g[f'p_flag_{tag}'].mean():.2f} "
                  f"control {g[f'c_flag_{tag}'].mean():.2f}")

    off = official.merge(d, on=["config", "pid"])
    y = off.is_robust.astype(float).to_numpy()
    print(f"\n   official train-main-v2 cases among them: n={len(off)}, robust share {y.mean():.2f}")
    for tag in [f"{name(c)}_{m}" for c in CAPS for m in ("flip", "skip")]:
        acc_p = ((~off[f"p_flag_{tag}"]) == off.is_robust.astype(bool)).mean()
        acc_c = ((~off[f"c_flag_{tag}"]) == off.is_robust.astype(bool)).mean()
        print(f"     cap {tag}: AUC of -flip rate perturbed {soft_auc(-off[f'p_rate_{tag}'].fillna(0), y):.2f} "
              f"control {soft_auc(-off[f'c_rate_{tag}'].fillna(0), y):.2f} | accuracy of the rule perturbed "
              f"{acc_p:.2f} control {acc_c:.2f} (always robust {y.mean():.2f})")
    low = off[off.config == robust_core.config_key("openai/gpt-oss-120b", "low")]
    print(f"   of which gpt-oss low: n={len(low)}, robust {int(low.is_robust.sum())}; flagged (3k, capped=flip) "
          f"perturbed {int(low.p_flag_3k_flip.sum())} control {int(low.c_flag_3k_flip.sum())}")
    g = d[d.config == robust_core.config_key("openai/gpt-oss-120b", "low")]
    print(f"   gpt-oss low, all consistently solved: flagged (3k, capped=flip) perturbed {int(g.p_flag_3k_flip.sum())}"
          f" / control {int(g.c_flag_3k_flip.sum())} of {len(g)}")

    print(f"\n3. majority-reference failures (3k cap): {int(d.major_fail.sum())} of {len(d)} consistently solved cases")

    print("\n4. base-accuracy signal against p_all (data/labels/soft_labels.csv)")
    soft = pd.read_csv(ROOT / "data/labels/soft_labels.csv")
    for path in sorted((ROOT / "data/samples").glob("*.jsonl")):
        share = {}
        for r in load_samples(path):
            if r["family"] == "original":
                done = [a for a, t in zip(r["answers"], r["truncated"]) if not t and a is not None]
                share[r["pid"]] = Counter(done).most_common(1)[0][1] / len(r["answers"]) if done else 0.0
        g = soft[(soft.config == path.stem) & soft.p_all.notna() & soft.pid.isin(share)]
        if len(g):
            print(f"   {path.stem:46s} n={len(g):4d}  base accuracy AUC {soft_auc(-g.base_acc, g.p_all):.2f}  "
                  f"majority share AUC {soft_auc(-g.pid.map(share), g.p_all):.2f}")

    print("\n5. answer lengths of original samples on consistently solved problems")
    for path in sorted((ROOT / "data/samples").glob("*.jsonl")):
        toks = []
        for r in load_samples(path):
            if r["family"] == "original" and r["pid"] in refs and (r["pid"], r["vid"]) in active:
                ok = [a == refs[r["pid"]] and not t for a, t in zip(r["answers"], r["truncated"])]
                if np.mean(ok) >= MIN_BASE:
                    toks += list(r["ntoks"])
        t = np.array(toks)
        print(f"   {path.stem:46s} median {np.median(t):6.0f} tokens, within 3k {np.mean(t <= 3072):.2f}")


if __name__ == "__main__":
    main()
