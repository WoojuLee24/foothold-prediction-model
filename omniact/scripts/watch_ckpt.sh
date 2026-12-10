#!/bin/bash
# 학습 중 가중치 자동 평가: 1000 반복마다 (model_N.pt, N % 1000 == 0) 걸음 진단 + 노은역 계단 한 벌을 그 학습의 GPU 에서.
#   bash scripts/watch_ckpt.sh <run 이름> <GPU> <play 과제> <팔 평가: tuck|rand25|orig>   (백그라운드로)
# 결과: results/ck_<run>_<N>_*.json · 요약은 scripts/summ_ckpt.py
cd "$(dirname "$0")/.."; source containers/env.sh; mkdir -p "$FPM_DATA/logs/train"
RUN=$1 G=$2 TASK=$3 ARMS=$4
D=$FPM_DATA; RD=$(ls -d $D/logs/rsl_rl/g1_fpm/*_$RUN 2>/dev/null | tail -1)
L=$D/logs/ck_$RUN; mkdir -p $L
case $ARMS in tuck) A="--arm_mode fix --arm_pose tuck";; rand25) A="--arm_mode rand --rand_frac 0.25 --fall_contact none";; orig) A="--arm_mode orig";; esac
S="--stair_mode straight --follow smooth --stair_wz 0.5 --multifloor_only --start_jitter_m 0.05 --start_jitter_deg 5 --seed 1"
while true; do
  [ -z "$RD" ] && RD=$(ls -d $D/logs/rsl_rl/g1_fpm/*_$RUN 2>/dev/null | tail -1)
  for ck in $(ls $RD/model_*.pt 2>/dev/null | sort -t_ -k2 -n); do
    n=$(basename $ck .pt | cut -d_ -f2); [ $((n % 1000)) -ne 0 ] && continue; [ $n -eq 0 -o $n -eq 30000 ] && continue  # 출발 가중치는 건너뜀
    out=$D/results/ck_${RUN}_${n}
    [ -f ${out}_done ] && continue
    c=/ws/data/logs/rsl_rl/g1_fpm/$(basename $RD)/model_$n.pt
    for v in 0.3 0.5; do
      NAME=fpmck_${RUN}_${n}_g$v GPU=$G bash containers/run.sh eval/r0_eval.py --headless --task $TASK --checkpoint $c --arm_mode fix --arm_pose tuck \
        --heights 0.16 --step_width 0.33 --vx_cmd $v --episode_s 40 --cmd_mode cont --envs_per_terrain 32 --tag ck_${RUN}_$n \
        --out /ws/data/results/ck_${RUN}_${n}_gait_v$v.json > $L/${n}_gait_v$v.log 2>&1
      NAME=fpmck_${RUN}_${n}_n$v GPU=$G bash containers/run.sh eval/noeun_walk_test.py --headless --task $TASK --checkpoint $c $A $S \
        --v_flat $v --v_stair $v --tag ck_${RUN}_$n --out /ws/data/results/ck_${RUN}_${n}_nv_stair_v$v.json > $L/${n}_nv_v$v.log 2>&1
    done
    touch ${out}_done
  done
  sleep 600
done
