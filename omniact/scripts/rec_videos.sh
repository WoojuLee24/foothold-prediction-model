#!/bin/bash
# 보고서용 노은역 영상 녹화 (평가만, 1 로봇 1 경로). GPU 0~3 에 두 줄씩.
cd "$(dirname "$0")/.."; source containers/env.sh; mkdir -p "$FPM_DATA/logs/train"
C="--headless --checkpoint /ws/data/ckpt/demo/model_30000.pt --stair_mode straight --follow smooth --stair_wz 0.5 --multifloor_only --seed 1 --video --video_length 3000"
L=$FPM_DATA/logs/rep_vid; mkdir -p $L
job(){ # gpu name key v extra...
  g=$1 n=$2 k=$3 v=$4; shift 4
  NAME=fpmv_${n}_$RANDOM GPU=$g bash containers/run.sh eval/noeun_walk_test.py $C --keys noeun:$k:multifloor --video_key noeun:$k:multifloor \
    --v_flat $v --v_stair $v "$@" --tag rep_$n --out /ws/data/results/rep_$n.json > $L/$n.log 2>&1
  echo "$n exit $?" >> $L/done.txt
}
( job 0 up05_tuck 1012 0.5 --arm_mode fix --arm_pose tuck; job 0 gate_default 1357 0.5 --arm_mode fix ) &
( job 1 dn05_tuck 1352 0.5 --arm_mode fix --arm_pose tuck; job 1 gate_tuck 1357 0.5 --arm_mode fix --arm_pose tuck ) &
( job 2 up03_tuck 1012 0.3 --arm_mode fix --arm_pose tuck; job 2 hold10R_tuck 1012 0.5 --arm_mode fix --arm_pose tuck --payload 1.0R ) &
( job 3 dn03_tuck 1352 0.3 --arm_mode fix --arm_pose tuck; job 3 rand25 1012 0.5 --arm_mode rand --rand_frac 0.25 --fall_contact none ) &
wait
echo ALL >> $L/done.txt
