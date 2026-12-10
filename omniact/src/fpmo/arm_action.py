"""팔 14 관절을 바깥에서 움직이는 관절 위치 행동 (fpm03).

정책은 upstream 과 같이 29 관절 행동을 내지만 (데모 가중치에서 그대로 이어 학습하려고), 팔 목표는 덮어씀.
에피소드마다 팔 방식을 뽑음: 기본 자세 고정 / 팔붙임 고정 / 무작위 (몇 초마다 새 목표, 속도 제한).
무작위 범위 = 기본 자세 ± frac × (관절 범위 / 2), frac 은 에피소드마다 U(0, rand_frac_max).
"""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

ARM_JOINTS = [".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint",
              ".*_wrist_roll_joint", ".*_wrist_pitch_joint", ".*_wrist_yaw_joint"]


class ArmExternalJointPositionAction(JointPositionAction):
    cfg: "ArmExternalJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        ids, names = self._asset.find_joints(ARM_JOINTS)
        self._arm_ids = ids
        # 행동 벡터 안 팔 칸 (이 행동 항의 관절 순서 기준). 행동 관리자에 이 항 하나뿐이라 열 번호 = 칸 번호.
        self._arm_cols = [self._joint_names.index(nm) for nm in names]
        n, d = self.num_envs, self.device
        self._arm_default = self._asset.data.default_joint_pos[:, ids].clone()
        self._arm_tuck = self._arm_default.clone()
        for k, nm in enumerate(names):
            if "shoulder_roll" in nm:
                self._arm_tuck[:, k] = 0.0
            elif "elbow" in nm:
                self._arm_tuck[:, k] = 1.0
        lim = self._asset.data.soft_joint_pos_limits[:, ids]
        self._lo, self._hi = lim[..., 0].clone(), lim[..., 1].clone()
        self._mode = torch.zeros(n, dtype=torch.long, device=d)  # 0 기본 · 1 팔붙임 · 2 무작위
        self._frac = torch.zeros(n, 1, device=d)
        self._base = self._arm_default.clone()
        self._target = self._arm_default.clone()
        self._goal = self._arm_default.clone()
        self._timer = torch.zeros(n, device=d)
        self._step_dt = env.step_dt
        self.reset(None)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        c = self.cfg
        k = self._mode[env_ids].numel()
        r = torch.rand(k, device=self.device)
        p0, p1 = c.mode_probs[0], c.mode_probs[0] + c.mode_probs[1]
        mode = torch.where(r < p0, 0, torch.where(r < p1, 1, 2))
        self._mode[env_ids] = mode
        base = torch.where((mode == 1).unsqueeze(-1), self._arm_tuck[env_ids], self._arm_default[env_ids])
        self._base[env_ids] = base
        self._target[env_ids] = base
        self._goal[env_ids] = base
        self._frac[env_ids] = c.rand_frac_max * torch.rand(k, 1, device=self.device)
        self._timer[env_ids] = 0.0

    def process_actions(self, actions):
        super().process_actions(actions)
        c = self.cfg
        self._timer -= self._step_dt
        new = (self._timer <= 0) & (self._mode == 2)
        if new.any():
            k = int(new.sum())
            half = 0.5 * (self._hi[new] - self._lo[new])
            g = self._base[new] + self._frac[new] * half * (2 * torch.rand(k, half.shape[1], device=self.device) - 1)
            self._goal[new] = torch.max(torch.min(g, self._hi[new]), self._lo[new])
            self._timer[new] = c.period[0] + (c.period[1] - c.period[0]) * torch.rand(k, device=self.device)
        step = c.rate * self._step_dt
        self._target += torch.clamp(self._goal - self._target, -step, step)
        # 고침 (03x 원인 가르기 12-10): 정책의 팔 출력은 몸에 영향이 없는데 '이전 행동' 관측 · 행동 변화 벌점에는 그대로 들어가서,
        # 엔트로피로 커진 팔 잡음이 관측을 흔들어 학습이 무너졌음. → 팔 칸을 '바깥 팔 목표와 같은 효과의 행동' 으로 바꿔 씀.
        cols = self._arm_cols
        scale = self._scale[:, cols] if isinstance(self._scale, torch.Tensor) else self._scale
        eq = (self._target - self._offset[:, cols]) / scale
        self._raw_actions[:, cols] = eq
        am = getattr(self._env, "action_manager", None)
        if am is not None:
            am._action[:, cols] = eq

    def apply_actions(self):
        super().apply_actions()
        self._asset.set_joint_position_target(self._target, joint_ids=self._arm_ids)


@configclass
class ArmExternalJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = ArmExternalJointPositionAction
    mode_probs: tuple[float, float] = (0.2, 0.2)  # (기본, 팔붙임), 나머지 = 무작위
    rand_frac_max: float = 0.5
    period: tuple[float, float] = (1.0, 3.0)
    rate: float = 1.5
