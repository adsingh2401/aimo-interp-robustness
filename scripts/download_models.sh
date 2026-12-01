#!/usr/bin/env bash
# Download the five competition models into the default HF cache. Resumable.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
for m in Qwen/Qwen3.5-4B Skywork/Skywork-OR1-Math-7B allenai/Olmo-3-7B-Think deepseek-ai/DeepSeek-R1-0528-Qwen3-8B; do
  hf download "$m" --quiet
  echo "done $m"
done
# gpt-oss ships duplicate weights under original/ and metal/ (~65 GB each); skip them.
hf download openai/gpt-oss-120b --exclude "original/*" --exclude "metal/*" --quiet
echo "done openai/gpt-oss-120b"
echo ALL_DOWNLOADS_OK
