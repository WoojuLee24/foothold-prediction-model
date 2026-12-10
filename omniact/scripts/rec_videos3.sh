#!/bin/bash
# 보고서 영상 다시 녹화: 따라가는 카메라 (진행 방향 뒤 1.8 m · 위 1.3 m · 옆 35°), 경로 끝까지.
cd "$(dirname "$0")/.."; source containers/env.sh; mkdir -p "$FPM_DATA/logs/train"
C="--headless --checkpoint /ws/data/ckpt/demo/model_30000.pt --stair_mode straight --follow smooth --stair_wz 0.5 --multifloor_only --seed 1 --video --cam follow --cam_dist 1.8 --cam_h 1.3 --cam_side_deg 35"
L=$FPM_DATA/logs/rep_vid3; mkdir -p $L
job(){ g=$1 n=$2 k=$3 v=$4 vl=$5; shift 5
  NAME=fpmv_${n}_$RANDOM GPU=$g bash containers/run.sh eval/noeun_walk_test.py $C --video_length $vl --keys noeun:$k:multifloor --video_key noeun:$k:multifloor \
    --v_flat $v --v_stair $v "$@" --tag rep3_$n --out /ws/data/results/rep3_$n.json > $L/$n.log 2>&1
  echo "$n exit $?" >> $L/done.txt; }
( job 0 gate_default 1357 0.5 8000 --arm_mode fix; job 0 up05_tuck 1012 0.5 3500 --arm_mode fix --arm_pose tuck ) &
( job 1 dn03_tuck 1352 0.3 6600 --arm_mode fix --arm_pose tuck; job 1 hold10R_tuck 1012 0.5 3500 --arm_mode fix --arm_pose tuck --payload 1.0R ) &
( job 2 gate_tuck 1357 0.5 6000 --arm_mode fix --arm_pose tuck; job 2 dn05_tuck 1352 0.5 4500 --arm_mode fix --arm_pose tuck; job 2 rand25 1012 0.5 3500 --arm_mode rand --rand_frac 0.25 --fall_contact none ) &
( job 3 up03_tuck 1012 0.3 5000 --arm_mode fix --arm_pose tuck; job 3 gate1402_default 1402 0.5 4000 --arm_mode fix ) &
wait
echo ALL >> $L/done.txt
