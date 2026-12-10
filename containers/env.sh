# source 해서 씀: source <fpm_omniact>/containers/env.sh   (g1_walk_rl 과 분리된 경로 · 의존 · 캐시)
# FPM_CODE = 이 저장소 (우리 래퍼), FPM_UP = upstream clone (수정 안 함), FPM_DATA = 데이터 (logs · results · jobs · assets)
export FPM_CODE="${FPM_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
_WS="$(cd "$FPM_CODE/../.." && pwd)"
export FPM_UP="${FPM_UP:-$_WS/src/foothold-prediction-model}"
export FPM_DATA="${FPM_DATA:-$_WS/data/fpm_omniact}"
export FPM_DEPS="${FPM_DEPS:-$_WS/pydeps_fpm}"
export FPM_CACHE="${FPM_CACHE:-$_WS/isaac_cache_fpm}"
export FPM_IMG="${FPM_IMG:-dnwn24/internnav:torch2.7.0-cuda12.8-isaacsim5.1.0-jazzy-a5000}"
export RUN="${RUN:-bash $FPM_CODE/containers/run.sh}"
