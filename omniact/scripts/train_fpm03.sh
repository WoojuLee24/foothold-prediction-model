#!/bin/bash
# fpm03 이어 학습: 데모 가중치 (30000) 에서 +10000 반복, 500 마다 저장. env 4096 (8192 면 같은 GPU 에서 평가가 메모리 부족 — 12-10)
#   GPU=1 bash scripts/train_fpm03.sh <이름> <과제> [추가 hydra 인자]
cd "$(dirname "$0")/.."; source containers/env.sh; mkdir -p "$FPM_DATA/logs/train"
: "${GPU:?}"; N=$1 T=$2; shift 2
NAME=$N bash containers/run.sh train/train_fpmo.py --headless --task $T --seed 1 --run_name $N --max_iterations 10000 --num_envs ${ENVS:-4096} \
  --resume /ws/data/ckpt/demo/model_30000.pt agent.save_interval=500 "$@" > $FPM_DATA/logs/train/$N.log 2>&1
