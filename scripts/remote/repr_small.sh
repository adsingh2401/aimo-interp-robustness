#!/bin/bash
# Representation-stability features for the four small models, sequentially on GPU 4 (shared).
cd ~/aimo/repo && source env.sh
export PATH="$HOME/aimo/env513/bin:$PATH" TOKENIZERS_PARALLELISM=false
for m in Skywork/Skywork-OR1-Math-7B deepseek-ai/DeepSeek-R1-0528-Qwen3-8B allenai/Olmo-3-7B-Think Qwen/Qwen3.5-4B; do
  CUDA_VISIBLE_DEVICES=4 python analysis/repr_stability.py --model $m --limit 100 >> logs/repr_small.log 2>&1
done
echo REPR_DONE >> logs/repr_small.log
