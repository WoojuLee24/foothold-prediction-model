#!/bin/bash
# 카메라 시점 시험: 0.3 내림 경로 1352 를 짧게 (영상 80 s), 세 설정
cd "$(dirname "$0")/.."; source containers/env.sh; mkdir -p "$FPM_DATA/logs/train"
C="--headless --checkpoint /ws/data/ckpt/demo/model_30000.pt --stair_mode straight --follow smooth --stair_wz 0.5 --multifloor_only --seed 1 --video --video_length 4000 --cam follow --arm_mode fix --arm_pose tuck --keys noeun:1352:multifloor --video_key noeun:1352:multifloor --v_flat 0.3 --v_stair 0.3"
L=$FPM_DATA/logs/rep_vid; mkdir -p $L
t(){ g=$1 n=$2; shift 2; NAME=fpmc_${n}_$RANDOM GPU=$g bash containers/run.sh eval/noeun_walk_test.py $C "$@" --tag $n --out /ws/data/results/camtest_$n.json > $L/camtest_$n.log 2>&1; echo "$n $?"; }
t 0 a --cam_dist 1.8 --cam_h 1.3 --cam_side_deg 35 &
t 1 b --cam_dist 2.4 --cam_h 2.0 --cam_side_deg 15 &
t 2 c --cam_dist 1.4 --cam_h 0.8 --cam_side_deg 60 &
wait
