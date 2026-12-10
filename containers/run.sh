#!/bin/bash
# 컨테이너 (Isaac Sim 5.1.0 · Isaac Lab 2.3.2) 안에서 python 스크립트 실행. g1_walk_rl 래퍼와 별개.
#   GPU=0 bash containers/run.sh up:scripts/play.py --headless ...     (up: = upstream 경로 기준, /ws/fpm)
#   GPU=0 bash containers/run.sh eval/xxx.py ...                         (그 외 = 이 저장소 기준, /ws/code)
#   GPU=none 이면 GPU 없이. NAME=<컨테이너 이름> 선택.
# 마운트: upstream → /ws/fpm (읽기 전용) · 우리 코드 → /ws/code (읽기 전용) · 데이터 → /ws/data (cwd) · 의존 → /ws/deps (읽기 전용)
# PYTHONPATH = /ws/deps:/ws/fpm:/ws/fpm/scripts:/ws/code/src:/ws/code/eval
set -e
: "${GPU:?GPU=<번호> 를 지정하세요 (예: GPU=0, 없이 돌리려면 GPU=none)}"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$FPM_DATA" "$FPM_CACHE"/{kit_cache,kit_data,kit_logs} "$FPM_CACHE"/home/.cache "$FPM_CACHE"/home/.local/share
if [ "$GPU" = none ]; then GPUARG=(); else GPUARG=(--gpus "\"device=$GPU\""); fi
SCRIPT=$1; shift
case "$SCRIPT" in up:*) SP="/ws/fpm/${SCRIPT#up:}";; *) SP="/ws/code/$SCRIPT";; esac
ARGS=$(printf '%q ' "$@")
exec docker run --rm ${NAME:+--name "$NAME"} "${GPUARG[@]}" \
  --user "$(id -u):$(id -g)" --group-add 1234 --network host --shm-size 16g \
  -e HOME=/ws/home -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES -e PYTHONHASHSEED=0 \
  -v "$FPM_UP:/ws/fpm:ro" -v "$FPM_CODE:/ws/code:ro" -v "$FPM_DATA:/ws/data" -v "$FPM_DEPS:/ws/deps:ro" \
  -v "$FPM_CACHE/home:/ws/home" \
  -v "$FPM_CACHE/kit_cache:/isaac-sim/kit/cache" -v "$FPM_CACHE/kit_data:/isaac-sim/kit/data" \
  -v "$FPM_CACHE/kit_logs:/isaac-sim/kit/logs" \
  --entrypoint bash "$FPM_IMG" \
  -c "cd /ws/data && PYTHONPATH=/ws/deps:/ws/fpm:/ws/fpm/scripts:/ws/code/src:/ws/code/eval /workspace/isaaclab/_isaac_sim/python.sh $SP $ARGS"
