#!/bin/bash
# White-box small entry: all local Olmo + DeepSeek official cases, fresh process each, transformers 5.13.
cd ~/aimo/repo && source env.sh
export PATH="$HOME/aimo/env513/bin:$PATH" TOKENIZERS_PARALLELISM=false
rm -rf /tmp/aimo_wb_test && mkdir -p /tmp/aimo_wb_test && cd /tmp/aimo_wb_test && unzip -q ~/aimo/repo/logs/aimo-small-whitebox.zip && cd ~/aimo/repo
CUDA_VISIBLE_DEVICES=4 python scripts/run_per_problem.py /tmp/aimo_wb_test --cases data/local-eval/train-main-v2 --fresh-process \
  --configs allenai/Olmo-3-7B-Think/default deepseek-ai/DeepSeek-R1-0528-Qwen3-8B/default > logs/test_whitebox.log 2>&1
echo WB_DONE >> logs/test_whitebox.log
