#!/bin/bash
cd ~/aimo/repo && source env.sh
nice python analysis/early_divergence.py > logs/early_div.log 2>&1
echo EARLY_DONE >> logs/early_div.log
