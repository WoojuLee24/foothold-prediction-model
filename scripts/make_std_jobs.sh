#!/bin/bash
# 노은역 + Isaac 계단 시험장 표준 평가 작업 줄 (g1_walk_rl tools/eval_std.sh · eval_jobs.py 와 같은 묶음, FPM 용).
#   bash scripts/make_std_jobs.sh <tag> <ckpt(/ws/data/...)> <arm_mode> [full|stair]  >> jobs.txt
# full : 노은역 13 (전체 192 × 0.5·0.3, 계단 52 × 0.5·0.3 × 흔들기 5) 에서 37dof 손가락 hold 대신 물건 3 (팔고정) + Isaac 27 + 마찰 0.4 계단 2
# stair: 노은역 계단 52 × 0.5·0.3 × 흔들기 5 (10 실행) + 걸음 진단 (단 0.16 · 폭 0.33, 0.3·0.5·0.8 cont, 3 실행)
tag=$1; ck=$2; am=$3; kind=${4:-full}; R=/ws/data/results
S="--stair_mode straight --follow smooth --stair_wz 0.5"; J="--start_jitter_m 0.05 --start_jitter_deg 5"
ne() { echo "std_${tag}_$1|eval/noeun_walk_test.py --headless --checkpoint $ck --arm_mode $am $S $2 --tag ${tag} --out $R/std_${tag}_$1.json"; }
r0() { echo "std_${tag}_$1|eval/r0_eval.py --headless --checkpoint $ck --arm_mode $am $2 --tag ${tag} --out $R/std_${tag}_$1.json"; }
if [ "$kind" = full ]; then
  for v in 0.5 0.3; do ne nv_all_v$v "--v_flat $v --v_stair $v"; done
fi
for v in 0.5 0.3; do for s in 1 2 3 4 5; do ne nv_stair_v${v}_j$s "--v_flat $v --v_stair $v --multifloor_only $J --seed $s"; done; done
if [ "$kind" = full ]; then
  for pl in 0.4R 1.0R 0.5LR; do ne nv_hold${pl}_stair_v0.5 "--v_flat 0.5 --v_stair 0.5 --multifloor_only --payload $pl"; done
  for vx in 0.3 0.5 0.8; do for m in cont stopgo stopgo_turn; do for w in 0.25 0.33 0.40; do
    r0 ev_${m}_v${vx}_w${w} "--heights 0.10,0.16,0.20 --step_width $w --vx_cmd $vx --episode_s 40 --cmd_mode $m --envs_per_terrain 32"; done; done; done
  for m in cont stopgo_turn; do r0 evf_f0.4_$m "--heights 0.10,0.16,0.20 --step_width 0.33 --vx_cmd 0.5 --episode_s 40 --cmd_mode $m --envs_per_terrain 32 --friction 0.4"; done
else
  for vx in 0.3 0.5 0.8; do r0 gait_v${vx} "--heights 0.16 --step_width 0.33 --vx_cmd $vx --episode_s 40 --cmd_mode cont --envs_per_terrain 32"; done
fi
