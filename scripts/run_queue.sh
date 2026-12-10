#!/bin/bash
# 작업 줄 파일을 GPU 여러 개로 나눠 돌림 (빈 GPU 가 다음 줄). 줄 = "<이름>|<run.sh 인자...>"
#   bash scripts/run_queue.sh <jobs.txt> 0,1,2,3
# 줄마다 로그 $FPM_DATA/logs/<로그폴더>/<이름>.log, 끝나면 DONE/FAIL 을 <jobs>.status 에 기록. 실패는 한 번 다시.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../containers/env.sh"
JOBS=$1; GPUS=$2; LOGD=${LOGD:-$FPM_DATA/logs/fpm01}; mkdir -p "$LOGD"
LOCK=$JOBS.lock; STATUS=$JOBS.status; touch "$STATUS"
next() { flock "$LOCK" bash -c 'n=$(cat "'"$JOBS"'.idx" 2>/dev/null || echo 0); l=$(sed -n "$((n+1))p" "'"$JOBS"'"); [ -z "$l" ] && exit 1; echo $((n+1)) > "'"$JOBS"'.idx"; echo "$l"'; }
worker() { g=$1
  while line=$(next); do
    name=${line%%|*}; args=${line#*|}
    for try in 1 2; do
      echo "$(date '+%F %T') START $name GPU $g try $try" >> "$STATUS"
      GPU=$g NAME=fpmq_${g}_$(echo "$name" | tr -c "a-zA-Z0-9_.-" _ | cut -c1-60)_$RANDOM bash "$FPM_CODE/containers/run.sh" $args > "$LOGD/$name.log" 2>&1 && { echo "$(date '+%F %T') DONE $name" >> "$STATUS"; break; }
      echo "$(date '+%F %T') FAIL $name try $try" >> "$STATUS"
    done
  done; }
IFS=, read -ra GA <<< "$GPUS"; for g in "${GA[@]}"; do worker "$g" & sleep 5; done; wait
echo "$(date '+%F %T') QUEUE_DONE" >> "$STATUS"
