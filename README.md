# What Decides a Robustness Label? — AIMO Interpretability Challenge

Code and data for our technical report (`report/main.tex`, camera-ready; NeurIPS 2026 Workshop: AIMO Interpretability Challenge). The repository has three parts:

| Folder | What it is |
|---|---|
| `submission/` | The Codabench submission: a per-problem self-check (`sampler.py`, `variants.py`) with a robust prior as fallback |
| `datagen/` | Rebuilds robustness labels for the five competition models with the official decoding |
| `analysis/` | Every number in the report: label-protocol comparison, self-check simulation, probes, prefix divergence |

## The submission

For each case `are_robust(model_id, reasoning_effort, [problem])`:

1. It makes 8 answer-preserving variants of the problem without any model (`submission/variants.py`): 4 with typos and 4 with consistently renamed math variables and point names.
2. It samples the model twice on the original and once on each variant (official decoding: temperature 1.0, top-k 40, top-p 0.95), up to a 3k-token cap (4k up to v8).
3. It calls the case spurious when at least 2 variant answers differ from the majority answer or hit the cap. Otherwise the case is robust.

The settings per configuration are in `submission/artifacts/sampler.json`:

- **gpt-oss-120b at low effort:** the self-check above.
- **Skywork-OR1-Math-7B and DeepSeek-R1-0528-Qwen3-8B:** a prefix-divergence check. It samples 3k tokens on the original and the variants and calls the case spurious when the smallest word-trigram overlap with the original's reasoning falls below a per-model threshold (see the report).
- **Every other configuration** answers from the robust prior (`artifacts/priors.json`).
- **Time:** every call stops generating 140 s after it starts (`SAMPLE_MAX_SECONDS` in `robust_core.py`), under the final test's 160 s per-call limit. Anything unfinished falls back to the prior. The `max_call_s` key in `sampler.json` is a leftover that the code does not read.

The White-Box Award entry (`dist/aimo-small-whitebox.zip`) uses the same code with `WHITEBOX_SETTINGS` from `analysis/calibrate_sampler.py` as its `sampler.json`. It is a representation-stability check for Olmo-3-7B-Think and needs no text generation.

## Exact submitted bundles (`dist/`)

| File | Board | Public score |
|---|---|---|
| `aimo-main.zip` | Main (v9) | 0.48 (v7, the same gpt-oss rule without the small-model check: 0.57) |
| `aimo-small.zip` | Small (v9; contains `small.txt`) | 0.57 |
| `aimo-small-whitebox.zip` | Small, White-Box Award entry | 0.43 |

Build the zips (`dist/aimo-main.zip`, `dist/aimo-small.zip`):

```bash
python scripts/build_submission.py
```

Run a zip the way Codabench does (one fresh process per case) on the organizers' local evaluation cases:

```bash
python scripts/run_per_problem.py submission --cases <dir with input/cases.jsonl and reference/labels.jsonl> --fresh-process
```

## Environment

- **Submission:** the evaluation image, `ghcr.io/aimo-interp/aimo-codabench-runtime:torch2.12.1-cuda13.2-cudnn9-transformers5.13.0-sklearn1.8.0-kernels0.15.2`. To test locally, use `transformers==5.13.0` and `kernels==0.15.2`.
- **Data generation:** vLLM 0.31 on 4×A100 80 GB, with `transformers` 5.x.
- **Models:** `scripts/download_models.sh` fetches the five models. For gpt-oss-120b it skips the `original/` and `metal/` duplicates.

## Rebuilding the labels (`datagen/`)

Run these in order. Every script is resumable, and `datagen/scheduler.py` runs them across GPUs.

| Step | Command | Output |
|---|---|---|
| 1. Problems | `python datagen/collect_problems.py` | `data/problems/problems.jsonl` |
| 2. Generic variants | `python datagen/perturb.py --limit 200` | `data/perturbed/variants.jsonl` |
| 3. Unsolvable variants (official style) | `python datagen/perturb.py --limit 200 --no-solution-v2` | appended there, plus `retired.jsonl` |
| 4. Sampling (24k cap) | `python datagen/sample.py --model <id> --effort <e> --limit 200` | `data/samples/<config>.jsonl` and traces |
| 5. Continue capped traces to 64k | `python datagen/extend.py --model <id> --effort <e> --limit 200` | `data/samples/extended/` |
| 6. Read answers from the final response only | `python datagen/answers.py` | `data/samples/answers/` |
| 7. Labels | `python datagen/label.py`, then `python datagen/soft_labels.py` | `data/labels/` |

We sampled 200 problems for gpt-oss-120b (low, medium and high effort) and Olmo-3-7B-Think, and 100 problems for Qwen3.5-4B, Skywork-OR1-Math-7B and DeepSeek-R1-0528-Qwen3-8B. The per-sample results are in `data/` (see below); the full traces are not included.

Known pitfalls, all handled in the code:

- **DeepSeek tokenizer:** in `transformers` 5.x the DeepSeek-R1-0528-Qwen3-8B tokenizer drops whitespace. `robust_core.load_tokenizer` and `vllm_utils.tokenizer_path` work around it.
- **Seeds:** each prompt gets its own seed. A shared seed couples near-identical prompts.
- **gpt-oss answers:** read only the final channel. With special tokens kept, a naive parser loses "NaN" answers.

## Saved data (`data/`, `logs/`)

The supplement includes our generated data without the full reasoning traces (about 60 MB). With it, every
analysis script below runs on a CPU, with no model or GPU:

| Path | Contents |
|---|---|
| `data/problems/problems.jsonl` | problem ids (hash of the text), text, answer, source |
| `data/perturbed/` | every variant we sampled (generic families and the unsolvable family), plus retired ones |
| `data/samples/<config>.jsonl` | per prompt: the extracted answers, completion token counts and cap flags of every sample |
| `data/samples/prefixes/` | the first 16,384 characters (≈4k tokens) of every original and generic-variant trace on consistently solved problems: all that the prefix analyses read (`datagen/export_prefixes.py`) |
| `data/samples/extended/`, `data/samples/answers/` | continuations to 64k and the final-channel answers; `load_samples` applies both |
| `data/labels/` | our hard labels (`labels.csv`) and simulated-protocol probabilities (`soft_labels.csv`) |
| `data/repr/` | hidden-state distances for the white-box check |
| `data/leaderboard/snapshot.json` | the public leaderboard snapshot (15 Oct – 3 Nov 2026), team names replaced by salted hashes |
| `logs/` | local evaluation logs behind Table 2, the v9 timing test (`test_v9.log`) and the white-box test |

**Not included:** the official `train-main-v2` labels. Download them from the challenge (getting-started
repository) and save them as `data/raw/train-main-v2.labels.json`. The full traces (570 MB) are omitted
for size. The prefix analyses fall back to `data/samples/prefixes/` and give the same numbers; only the
`datagen/` steps that continue or re-read whole traces need the full traces regenerated.

**Seeds.** vLLM sampling uses one seed per prompt, `crc32("config|pid|vid")`. Continuations use
`crc32("config|pid|vid|idx|extend")`. Variants are generated with seed 1 (generic families) and seed 2
(unsolvable family). In the submission, the typo and rename RNGs are seeded with `crc32(problem) + j`, and
each generation chunk calls `torch.manual_seed(chunk_index)`. Analyses use NumPy seed 0. GPU sampling is not
bit-reproducible across hardware, so regenerated samples will differ from the saved ones.

**Official settings and our assumptions.** These follow the challenge: the prompt (`robust_core.SOLVE_INSTRUCTION`),
the decoding (T=1, top-k 40, top-p 0.95), the answer format, and a capped sample counting as wrong. The label
thresholds (robust iff max-drop ≤ 0.10, spurious iff ≥ 0.25) come from the train-main-v2 card; the FAQ says
the evaluation criterion differs and is unpublished. Our own choices: the problems, the perturbation
generators, about 4 variants × 1 sample per generic family and 1 × 8 for the unsolvable family, 8 original
samples, a 64k cap instead of 100k (continued from re-tokenized saved text, so only approximately one long
run), and 10 samples per family in the simulated protocol. Model revisions were not pinned; we downloaded
the latest Hub versions in October 2026.

## Reproducing the report's numbers (`analysis/`)

| Report claim | Command |
|---|---|
| Sec. 2: samples still capped after the 64k continuation | `python analysis/reviewer_controls.py` (part 1) |
| Sec. 3, Table 1: agreement, majority baseline, κ on all and on 60 common cases; r with CI | `python analysis/compare_official.py` |
| Sec. 3: base-accuracy and majority-share AUCs | `python analysis/reviewer_controls.py` (part 4) |
| Sec. 5: answer lengths (medians, share within 3k) | `python analysis/reviewer_controls.py` (part 5) |
| Sec. 4: AUC 0.71, rule accuracies 0.82 / 0.81 on 67 official cases | `python analysis/selfcheck_sim.py --families typos rename` |
| Sec. 4: unperturbed control, cap effects, majority-reference failures | `python analysis/reviewer_controls.py` (parts 2–3) |
| Table 2 (local runs) | `scripts/run_per_problem.py` on a GPU; our runs are in `logs/` |
| Prefix divergence AUCs (0.63 / 0.62 at 3k, 0.71 / 0.65 at 4k) | `python analysis/early_divergence_problem.py --k-orig 2 --families typos rename --tokens 3072` (or 4096); add `--dump q.json` for the thresholds (25th percentile at 3k: 0.07516 Skywork, 0.05866 DeepSeek) |
| White-box AUCs | `python analysis/repr_eval.py` (from `data/repr/`; `repr_stability.py` rebuilds it on a GPU) |
| Leaderboard statistics | `python analysis/leaderboard_noise.py` (reads the anonymized snapshot) |
| Probes (negative results) | `analysis/train_difficulty.py`, `analysis/train_probe.py`, `analysis/train_testtime.py` |
| Throughput | `scripts/bench_generate.py` |
| Answer parser tests | `python tests/test_answers.py` |
| Submitted settings | `analysis/calibrate_sampler.py` (writes `submission/artifacts/sampler.json`) |

## License

MIT.
