#!/bin/bash
# v9 timing test with the real 140 s per-call budget (final test: 160 s hard limit per call).
cd ~/aimo/repo && source env.sh
export PATH="$HOME/aimo/env513/bin:$PATH" TOKENIZERS_PARALLELISM=false
G=${1:-0}
CUDA_VISIBLE_DEVICES=$G python scripts/run_per_problem.py submission --cases data/local-eval/train-main-v2 --fresh-process \
  --configs openai/gpt-oss-120b/low Skywork/Skywork-OR1-Math-7B/default deepseek-ai/DeepSeek-R1-0528-Qwen3-8B/default --per-config 2 > logs/test_v9.log 2>&1
echo V9_DONE >> logs/test_v9.log
