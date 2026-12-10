# 새 서버 세팅 (fpm_omniact)

[← 목차](README.md)

경로 규칙 (`containers/env.sh`): `<WS>/src/fpm_omniact` (이 저장소) 를 기준으로
- `<WS>/src/foothold-prediction-model` = upstream (수정 안 함)
- `<WS>/data/fpm_omniact` = 데이터 (assets · ckpt · logs · results · jobs)
- `<WS>/pydeps_fpm` = rsl-rl-lib 3.3.0
- `<WS>/isaac_cache_fpm` = Isaac 캐시
- 이미지 `FPM_IMG` (기본 `dnwn24/internnav:torch2.7.0-cuda12.8-isaacsim5.1.0-jazzy-a5000`, Isaac Sim 5.1.0 · Isaac Lab 2.3.2). 서버에 맞는 이미지면 `export FPM_IMG=...` 로 바꿈.

## docker 없는 서버 (apptainer)
`export FPM_RUNTIME=apptainer FPM_IMG=<sandbox 경로>` 를 먼저 하면 `containers/run.sh` · `setup_deps.sh` 가 apptainer 로 돎 (예: 6000pro `FPM_IMG=/data/users/dnwn24/sandbox/internnav`). 컨테이너 이름 (NAME) 은 무시됨. sandbox 안 Isaac 경로가 `/workspace/isaaclab/_isaac_sim/python.sh` 가 아니면 알려 줄 것.
- `FPM_DATA` 안의 링크 (assets/* · ckpt/demo) 는 run.sh 가 실제 위치를 자동으로 APPTAINER_BIND 에 더함 (`--containall` 은 바인드 안 된 경로로 가는 링크를 못 따라감).
- assets 를 이미 가진 서버면 링크: `ln -s /data/users/dnwn24/g1_rl/assets/* $WS/data/fpm_omniact/assets/` (6000pro).

## 순서
```bash
WS=<작업 폴더>; mkdir -p $WS/src $WS/data/fpm_omniact/{assets,ckpt,logs/train,results,jobs}
cd $WS/src
git clone -b omniact https://github.com/woojulee24/foothold-prediction-model.git   # upstream (284555b) + omniact/ (이 코드)
ln -s $WS/src/foothold-prediction-model/demo $WS/data/fpm_omniact/ckpt/demo      # 데모 가중치
cd foothold-prediction-model/omniact
bash containers/setup_deps.sh                                                     # rsl-rl-lib 3.3.0 → $WS/pydeps_fpm
GPU=0 bash containers/run.sh scripts/check_import.py                              # 확인
# 연결층 · test_lowbody 용 TorchScript 정책 내보내기 (ckpt/demo/exported/policy.pt 는 저장소에 없음).
# exported/ 가 생기면 Ctrl+C (play.py 는 내보낸 뒤 시뮬을 계속 돌림)
GPU=0 bash containers/run.sh up:scripts/play.py --headless --num_envs 1 --checkpoint /ws/data/ckpt/demo/model_30000.pt
```
- upstream 파일은 고치지 않음 (omniact/ 폴더만 더함). upstream 갱신은 `git pull upstream main` 후 omniact 브랜치에 merge.

## 데이터 (assets, 저장소에 없음)
| 파일 | 쓰는 곳 | 출처 |
|---|---|---|
| `g1_wbc/g1_29dof_with_hand.usd` (+ 메쉬, 38 MB) | Dex3 몸 (03b) | NVIDIA GR00T WBC 저장소 G1 asset |
| `noeun_station_collision.usdz` (2.2 GB) · `noeun_collision_phys.usd` · `noeun_collision_phys_fric.usd` · `eps_face_g0.json` | 노은역 평가 | 노은역 VLN 데이터 (내부) |

## 학습
- fpm02 재현: `GPU=0 bash scripts/train_fpm02.sh` (8192 env, 40000 반복). 같은 GPU 에 평가를 같이 돌리면 PhysX 메모리 부족이 날 수 있음 (24 GB 기준).
- 자동 평가: `bash scripts/watch_ckpt.sh <run> <GPU> FPM-G1-Play-v0 orig`.

## 1 · 2 · 3 돌리기 (A5000 에서 한 것과 같게)
1. 넘어짐 다시 판정 (21 실행): `cp jobs/fpm01_nc.txt $WS/data/fpm_omniact/jobs/ && bash scripts/run_queue.sh $WS/data/fpm_omniact/jobs/fpm01_nc.txt 0` → `results/std_fpm_demo_arm*nc_*.json`. 정리 `python3 scripts/summ_std.py`.
2. 연결층 검증: `GPU=0 bash containers/run.sh train/test_lowbody.py --headless` → 관측 · 행동 최대 차이가 1e-5 이하면 통과 (A5000: 9e-8 · 1.7e-6).
3. fpm02 재현: `GPU=0 bash scripts/train_fpm02.sh`.
