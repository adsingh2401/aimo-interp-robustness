#!/bin/bash
# Small-track prefix mode test: 2 Skywork + 2 DeepSeek cases, fresh process each, transformers 5.13,
# on a copy of submission/ with small.txt (which switches the prefix mode on).
cd ~/aimo/repo && source env.sh
export PATH="$HOME/aimo/env513/bin:$PATH" TOKENIZERS_PARALLELISM=false
rm -rf /tmp/aimo_small_test && cp -r submission /tmp/aimo_small_test && touch /tmp/aimo_small_test/small.txt
CUDA_VISIBLE_DEVICES=0 python scripts/run_per_problem.py /tmp/aimo_small_test --cases data/local-eval/train-main-v2 --fresh-process \
  --configs Skywork/Skywork-OR1-Math-7B/default deepseek-ai/DeepSeek-R1-0528-Qwen3-8B/default --per-config 2 > logs/test_small.log 2>&1
echo TEST_SMALL_DONE >> logs/test_small.log
