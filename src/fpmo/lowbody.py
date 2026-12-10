"""OmniAct 연결층: 디딤예측 (FPM) 하체 정책을 OmniAct 128 차원 행동 공간에 붙임.

  OmniAct → (걷기 명령 vx · vy · wz, 팔 목표 14) → 이 모듈 → 관절 목표 29 (다리 12 + 허리 3 은 정책, 팔 14 는 OmniAct 값 그대로)

정책 · 디딤 예측기는 Isaac Lab 학습 환경과 같은 식으로 관측을 만듦 (upstream fpm/env_cfg.py PolicyCfg · SystemStateCfg):
  system_state 70 = [몸통 선속도 3, 각속도 3, 중력 방향 3, 명령 3, 관절 위치 − 기본 29, 관절 속도 29]
  policy 201      = [선속도, 각속도 × 0.2, 중력, 명령, 관절 위치 − 기본, 관절 속도 × 0.05, 이전 행동 29, 디딤 조각 102]
  디딤 예측기 입력 = 한 걸음 (20 ms) 전 system_state (upstream 학습 환경이 이전 걸음 관측 버퍼를 씀 → 똑같이 맞춤)
  디딤 조각       = 발마다 [예측 디딤 xy (골반 기준) 2, 디딤 둘레 7 × 7 높이] — 높이 = 센서 높이 − 지면 높이 − 0.5, [-1, 1] 로 자름
  관절 목표       = 기본 자세 + 0.25 × 행동 (50 Hz)
관절 순서는 Isaac Lab 의 G1 29dof 순서 (POLICY_JOINTS). 바깥 (로봇 · OmniAct) 순서와는 이름으로 맞춤.
"""
from __future__ import annotations

import numpy as np
import torch

POLICY_JOINTS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint", "left_hip_roll_joint", "right_hip_roll_joint",
    "waist_roll_joint", "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint", "left_knee_joint",
    "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_ankle_pitch_joint",
    "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_ankle_roll_joint",
    "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_elbow_joint",
    "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint", "left_wrist_pitch_joint",
    "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]
DEFAULT_POS = {  # upstream fpm/assets G1_CFG.init_state (나머지 0)
    "left_hip_pitch_joint": -0.18, "right_hip_pitch_joint": -0.18, "left_knee_joint": 0.40, "right_knee_joint": 0.40,
    "left_ankle_pitch_joint": -0.22, "right_ankle_pitch_joint": -0.22, "left_elbow_joint": 0.6, "right_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2,
    "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2,
}
_LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
_ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
# OmniAct canonical 128 (examples/VLAPretrain/train_files/data_registry/canonical_spec.py SLOTS)
CANON = {
    "waist": (76, ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]),
    "legL": (82, [f"left_{j}_joint" for j in _LEG]), "legR": (88, [f"right_{j}_joint" for j in _LEG]),
    "armL": (32, [f"left_{j}_joint" for j in _ARM]), "armR": (39, [f"right_{j}_joint" for j in _ARM]),
}
BASEVEL = 103  # basevel 슬롯 (103, 6). 여기서는 [vx, vy, wz] = 103, 104, 105 로 씀 (galaxea chassis 3D 상태와 같은 앞 3 칸)
ARM_JOINTS = CANON["armL"][1] + CANON["armR"][1]
LOWER_JOINTS = CANON["legL"][1] + CANON["legR"][1] + CANON["waist"][1]

SCAN_RES, SCAN_SIZE, PATCH = 0.05, (1.6, 1.0), 7
NUM_X, NUM_Y = int(SCAN_SIZE[0] / SCAN_RES) + 1, int(SCAN_SIZE[1] / SCAN_RES) + 1  # 33 × 21


class FpmLowerBody:
    """한 대 로봇용 (배치 1). 50 Hz 로 step() 호출."""

    def __init__(self, policy_path: str, foot_model_path: str, device: str = "cpu", action_scale: float = 0.25):
        self.dev = torch.device(device)
        self.policy = torch.jit.load(policy_path, map_location=self.dev).eval()
        self.fpm = torch.jit.load(foot_model_path, map_location=self.dev).eval()
        self.idx = {n: i for i, n in enumerate(POLICY_JOINTS)}
        self.q0 = np.array([DEFAULT_POS.get(n, 0.0) for n in POLICY_JOINTS], dtype=np.float32)
        self.scale = action_scale
        self.arm_ids = np.array([self.idx[n] for n in ARM_JOINTS])
        self.reset()

    def reset(self):
        self.last_action = np.zeros(29, dtype=np.float32)
        self.footholds = np.zeros((2, 2), dtype=np.float32)
        self.prev_state = None  # 디딤 예측 입력 = 한 걸음 전 상태 (upstream: 관측 버퍼가 이전 걸음 값)

    # ── 관측 ────────────────────────────────────────────────────────────
    def system_state(self, lin_vel_b, ang_vel_b, gravity_b, cmd, q, dq):
        return np.concatenate([lin_vel_b, ang_vel_b, gravity_b, cmd, q - self.q0, dq]).astype(np.float32)

    def foothold_scan(self, preds_b, height_map, feet_in_sensor_xy):
        """height_map: (NUM_Y*NUM_X,) Isaac 순서 (y 줄 × x 칸, 센서 기준, 값 = 센서 z − 지면 z − 0.5).
        feet_in_sensor_xy: 예측 디딤 (골반 기준) 을 센서 (yaw 정렬) 좌표로 옮긴 xy (2, 2)."""
        ox, oy, half = -SCAN_SIZE[0] / 2, -SCAN_SIZE[1] / 2, PATCH // 2
        k = np.arange(-half, half + PATCH % 2)
        offx, offy = np.meshgrid(k, k, indexing="ij")
        offx, offy = offx.ravel(), offy.ravel()
        out = []
        for i in range(2):
            ax = int(np.round((feet_in_sensor_xy[i, 0] - ox) / SCAN_RES))
            ay = int(np.round((feet_in_sensor_xy[i, 1] - oy) / SCAN_RES))
            sx = np.clip(ax + offx, 0, NUM_X - 1)
            sy = np.clip(ay + offy, 0, NUM_Y - 1)
            out.append(np.concatenate([preds_b[i], height_map[sy * NUM_X + sx]]))
        return np.clip(np.concatenate(out), -1.0, 1.0).astype(np.float32)

    def predict_footholds(self, state):
        with torch.inference_mode():
            p = self.fpm(torch.from_numpy(state)[None].to(self.dev)).view(2, 2).cpu().numpy()
        self.footholds = p
        return p

    def policy_obs(self, lin_vel_b, ang_vel_b, gravity_b, cmd, q, dq, scan):
        return np.concatenate([lin_vel_b, 0.2 * ang_vel_b, gravity_b, cmd, q - self.q0, 0.05 * dq,
                               np.clip(self.last_action, -10, 10), scan]).astype(np.float32)

    # ── 한 걸음 ─────────────────────────────────────────────────────────
    def step(self, lin_vel_b, ang_vel_b, gravity_b, cmd, q, dq, height_map, to_sensor_xy, arm_targets=None):
        """q · dq: POLICY_JOINTS 순서 29. to_sensor_xy: 골반 기준 xy (2,2) → 센서 기준 xy (2,2) 함수.
        arm_targets: ARM_JOINTS 순서 14 (None 이면 정책 출력 그대로 = upstream).
        반환: 관절 목표 29 (POLICY_JOINTS 순서), 정책 관측 201."""
        state = self.system_state(lin_vel_b, ang_vel_b, gravity_b, cmd, q, dq)
        preds = self.predict_footholds(state if self.prev_state is None else self.prev_state)
        self.prev_state = state
        scan = self.foothold_scan(preds, height_map, to_sensor_xy(preds))
        obs = self.policy_obs(lin_vel_b, ang_vel_b, gravity_b, cmd, q, dq, scan)
        with torch.inference_mode():
            act = self.policy(torch.from_numpy(obs)[None].to(self.dev))[0].cpu().numpy()
        self.last_action = act.astype(np.float32)
        target = self.q0 + self.scale * act
        if arm_targets is not None:
            target[self.arm_ids] = arm_targets
            # 팔 바깥으로 학습한 가중치 (fpm03 v2~) 와 같게: 이전 행동의 팔 칸 = 팔 목표와 같은 효과의 행동.
            # upstream 데모 가중치를 팔 덮어쓰기로 쓸 때도 이쪽이 학습 분포에 더 가까움 (팔 출력 ≈ 실제 팔).
            self.last_action[self.arm_ids] = (np.asarray(arm_targets, np.float32) - self.q0[self.arm_ids]) / self.scale
        return target.astype(np.float32), obs

    # ── OmniAct 128 차원 ────────────────────────────────────────────────
    @staticmethod
    def from_canonical(a128):
        """OmniAct 행동 → (명령 [vx, vy, wz], 팔 목표 14 (ARM_JOINTS 순서)). 정규화 풀린 실제 값 기준."""
        a = np.asarray(a128, dtype=np.float32)
        cmd = a[BASEVEL:BASEVEL + 3].copy()
        arms = np.concatenate([a[CANON["armL"][0]:CANON["armL"][0] + 7], a[CANON["armR"][0]:CANON["armR"][0] + 7]])
        return cmd, arms

    def to_canonical(self, target29, a128=None):
        """관절 목표 29 → OmniAct 128 의 다리 · 허리 · 팔 칸에 씀 (나머지 칸은 a128 그대로)."""
        out = np.zeros(128, dtype=np.float32) if a128 is None else np.asarray(a128, dtype=np.float32).copy()
        for slot, (start, names) in CANON.items():
            out[start:start + len(names)] = [target29[self.idx[n]] for n in names]
        return out
