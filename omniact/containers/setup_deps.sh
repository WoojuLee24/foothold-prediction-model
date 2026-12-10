#!/bin/bash
# 서버마다 한 번: 컨테이너 python 으로 rsl-rl-lib 3.3.0 (upstream 요구) 을 $FPM_DEPS 에 설치. 이미지 · pydeps_g1 은 안 건드림.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$FPM_DEPS"
if [ "${FPM_RUNTIME:-docker}" = apptainer ]; then
  apptainer exec --cleanenv --containall --env HOME=/tmp --bind "$FPM_DEPS:/ws/deps" "$FPM_IMG" \
    /workspace/isaaclab/_isaac_sim/python.sh -m pip install --no-deps --target /ws/deps rsl-rl-lib==3.3.0
  echo "설치: $FPM_DEPS"; ls "$FPM_DEPS"; exit 0
fi
docker run --rm --user "$(id -u):$(id -g)" --group-add 1234 --network host -e HOME=/tmp -v "$FPM_DEPS:/ws/deps" --entrypoint bash "$FPM_IMG" \
  -c "/workspace/isaaclab/_isaac_sim/python.sh -m pip install --no-deps --target /ws/deps rsl-rl-lib==3.3.0"
echo "설치: $FPM_DEPS"; ls "$FPM_DEPS"
