#!/bin/bash
# fpm02 재현 학습: upstream train.py 그대로 (Isaac Lab 2.3.2 · rsl-rl 3.3.0, 8192 env, 40000 반복, 시드 1).
#   GPU=0 bash scripts/train_fpm02.sh [추가 인자]
cd "$(dirname "$0")/.."; source containers/env.sh; mkdir -p "$FPM_DATA/logs/train"
: "${GPU:?}"
NAME=fpm02_repro_s1 bash containers/run.sh up:scripts/train.py --headless --seed 1 --run_name fpm02_repro_s1 "$@" \
  > $FPM_DATA/logs/train/fpm02_repro_s1.log 2>&1
