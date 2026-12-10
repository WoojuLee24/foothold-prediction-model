# fpm_omniact — 공개 계단 보행 repo 가져와 OmniAct 에 붙이기 (12-09~)

이 저장소 (`gd_rl/workspace/src/fpm_omniact`) 는 g1_walk_rl 과 **분리**. 참고만: g1_walk_rl 문서 (`gd_vla/workspace/src/OmniAct/g1_walk_rl/docs/` — 1차 results/ · 2차 exp2/ · 직접 학습 계획 exp3/, gd_rl1 세션)

따로 둔 이유: 1 · 2차와 g1_walk_rl exp3 의 3단계는 Isaac Lab G1 Rough (구형 37dof, 팔 5 관절) 에 보상을 붙여 왔는데, 계단에서는 잰걸음 (한 칸 3~6 걸음) 이었고 박자를 넣으면 잘 넘어졌다. 몸도 OmniAct 컵 집기 몸 (G1 29dof + Dex3, 팔 7 관절) 과 맞지 않는다. 이 트랙은 **공개 repo (코드 + 가중치) 를 가져와 OmniAct 하체 자리에 붙인다.**
문서 하나 = 실험 하나 (위에 결과, 아래에 계획). 숫자는 모두 A5000.

- 새 서버 세팅: [SETUP.md](SETUP.md)

## 조건 (사용자 결정 12-09)

| # | 조건 | 판정 |
|---|---|---|
| C1 | OmniAct 에 연결 | G1 29dof · 명령 vx, vy, wz · **다리 12 + 허리 3 만 씀, 팔 14 는 OmniAct 가 냄** |
| C2 | 지형지도 사용 | 관측에 height map (계단 오르내림이라 필수) |
| C3 | 공개 코드 | 학습 코드까지 |
| C4 | 공개 checkpoint + 재현 | 공개 코드로 같은 수준 재현 |
| C5 | 사람처럼 (잰걸음 안 됨) | 계단 한 칸 **2 걸음 이하** |
| C6 | 느려도 안 넘어짐 | **0.3 m/s** 계단 |
| C7 | 물건 들고 안정 | **여러 종류** (범위는 정할 것) |
| C8 | 계단에서 안 넘어짐 | 노은역 계단 · Isaac 계단 시험장 · repo 자체 평가 |
| C9 | 라이선스 · 환경 | 비상업 괜찮음 · 시뮬부터 |

후보 조사 보고서 (조건 × 후보 표): https://claude.ai/artifact/WBYQb7vaUdYSCaGLW1S9i9 → 1순위 **ETH leggedrobotics/foothold-prediction-model** (논문 "Watch Your Step", arXiv 2610.29612, MIT).

## 이름 규칙

모델 이름 = **[출처]-[출발]-[팔 처리]** (설정이 이름에 보이게).
- 출처: **디딤예측** = foothold-prediction-model (`fpm`)
- 출발: **데모** = repo 의 `demo/model_30000.pt` (`demo`) · **재현-N** = 공개 설정 그대로 우리가 학습 (`repro1`) · **이어-N** = 우리 조건으로 이어 학습 (`cont1`)
- 팔 처리 (평가 조건): **원본** = 정책이 29 관절 다 냄 (`orig`) · **팔고정** = 다리 + 허리만 쓰고 팔은 고정 자세 (`armfix`) · **팔무작위** = 팔은 바깥에서 무작위로 움직임 (`armrand`) · **물건** = 팔고정 + 손에 무게 (`hold<kg>`)
- 평가 태그 예: `fpm_demo_armfix` = 디딤예측-데모, 팔고정 평가.

## 실험 목록

| # | 문서 | 무엇 | 상태 |
|---|---|---|---|
|  | [night_1210.md](night_1210.md) | **밤 계획 12-10 00:30~10:00**: fpm01 준비 · repo 평가 · 노은역 평가 | **끝** (04:28) |
| 01 | [01_fpm_demo_eval.md](01_fpm_demo_eval.md) | 디딤예측-데모: 다리 + 허리만 잘라 쓰기. repo 평가 환경 + 노은역 · Isaac 계단 시험장 평가 (학습 없음) | **끝 (12-10 04:28)** — C6 · C7 · C8 p8a 수준, **C5 (한 칸 2 걸음) 미충족**, 팔 자세 · 움직임 영향 |
| 02 | [02_fpm_repro.md](02_fpm_repro.md) | 디딤예측-재현-1: 공개 설정 그대로 학습 (C4) + **기존 모델 (구조 · 학습 · 보상) 설명** | **학습 중** (12-10 11:31~, GPU 0, 약 3.3 일) |
| 03 | [03_fpm_cont.md](03_fpm_cont.md) | 디딤예측-이어-1: 팔 바깥 무작위 · 물건 · 보폭 보상 · Dex3 몸 (세 판) | **학습 중** (12-10 11:48~, GPU 1~3) |
|  | (아래 절) | OmniAct 연결층 `src/fpmo/lowbody.py` | **끝** — Isaac 학습 환경과 관측 · 행동 일치 (차이 1e-7 · 1e-6) |

- exp3 (직접 학습) 과의 관계: exp3 §1 은 "계단 되는 omniact 용 하체 공개본 없음 → 새로 학습" 결론. 이 트랙은 그 표에 없던 ETH 디딤예측 (2026-10 공개) 을 먼저 시험해, 쓸 만하면 exp3 4-1 ~ 4-3 의 출발점 · 비교 대상으로 쓴다.

## 저장소 모양 (g1_walk_rl 과 분리, 12-10 사용자 지시)

```
gd_rl/workspace/
├── src/foothold-prediction-model/   ← upstream git clone 그대로 (커밋 고정, 수정 안 함)
├── src/fpm_omniact/                 ← 우리 래퍼 (git): docs/ · containers/run.sh · eval/ (팔 덮어쓰기 · 무게 · 노은역 어댑터) · scripts/
├── pydeps_fpm/                      ← 컨테이너 python 으로 pip --target: rsl-rl-lib 3.3.0 + upstream 패키지 (g1 의 pydeps_g1 과 따로)
└── data/fpm_omniact/                ← logs/ · results/ · jobs/ · 노은역 assets (data/g1_walk_rl 에서 복사)
```
- 이미지는 같은 것 (`dnwn24/internnav:...isaacsim5.1.0-jazzy-a5000`, Isaac Lab 2.3.2). 캐시도 따로 (`isaac_cache_fpm`).
- 노은역 · Isaac 계단 시험장 · 걸음 진단 코드는 g1_walk_rl 에서 **복사해 와서** 이 저장소 eval/ 에 둠 (import 안 함 → 서로 안 엮임).

## OmniAct 연결층 (`src/fpmo/lowbody.py`, 12-10)

OmniAct 128 차원 행동 → 걷기 명령 + 팔 목표 → 디딤예측 정책 → 관절 목표 29 → (다리 · 허리 · 팔) 을 다시 128 차원 칸에.
- 슬롯 (OmniAct `canonical_spec.py`): 허리 76~78 (yaw · roll · pitch) · 다리 왼 82~87 / 오른 88~93 (hip pitch · roll · yaw · knee · ankle pitch · roll) · 팔 왼 32~38 / 오른 39~45 · 걷기 명령 = basevel 103~105 (vx · vy · wz, 앞 3 칸으로 정함 — OmniAct 쪽 G1 걷기 데이터가 생기면 맞출 것).
- `FpmLowerBody.step(선속도, 각속도, 중력, 명령, q, dq, 높이 지도 33×21, 골반→센서 좌표 함수, 팔 목표 14)` → 관절 목표 29 (POLICY_JOINTS 순서). `from_canonical` · `to_canonical` 로 128 차원과 오감.
- 검증 (`train/test_lowbody.py`): Isaac `FPM-G1-Play-v0` 300 걸음 동안 환경이 만든 정책 관측 · 행동과 연결층 값 비교 → 최대 차이 관측 9e-8 · 행동 1.7e-6. 처음엔 달랐던 두 곳: (1) 디딤 예측 입력이 **한 걸음 전 상태** (upstream 관측 버퍼) → 맞춤, (2) 평가 환경의 기본 자세 ±0.01 무작위 → 연결층은 기본값 그대로 (무작위화 탓).
- 쓸 파일: 정책 `ckpt/demo/exported/policy.pt` (TorchScript) · 디딤 예측기 `ckpt/demo/foot_model_29502.pt`. 학습한 가중치는 upstream `play.py` 로 내보내면 같은 모양.
