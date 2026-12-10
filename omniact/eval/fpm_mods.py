"""fpm_omniact 평가 감싸기 — upstream (foothold-prediction-model) 은 고치지 않고 환경 설정 · 실행 중에 덮어쓴다.

OmniAct 연결 방식 시험:
  arm_mode = orig : 정책이 29 관절 다 냄 (upstream 그대로)
           = fix  : 다리 12 + 허리 3 만 정책, 팔 14 는 기본 자세 고정 (바깥에서 목표각)
           = rand : 다리 + 허리만 정책, 팔은 몇 초마다 새 무작위 목표로 천천히 움직임 (VLA 흉내)
  팔 덮어쓰기는 행동 처리 뒤 (apply_actions) 관절 목표를 바꾸는 방식 → 정책의 '이전 행동' 관측은 정책 자신의 출력 그대로
  (배치 때도 정책 출력 버퍼를 그대로 되먹임), 관절 위치 · 속도 관측은 실제 값.
  payload  = "0.4R" / "1.0R" / "0.5LR" : 손목 끝 링크 (wrist_yaw_link) 에 무게 더함 (startup 이벤트, operation add).
  vx       = 속도 고정 (lin_vel_x=(v,v), vy=wz=0, 정지 · 회전 env 없음).
"""
from __future__ import annotations

import torch

# isaaclab 은 AppLauncher 뒤에만 import 가능 → 함수 안에서 import

ARM_REGEX = ".*_(shoulder_pitch|shoulder_roll|shoulder_yaw|elbow|wrist_roll|wrist_pitch|wrist_yaw)_joint"
PAYLOADS = {
    "0.4R": {"right": 0.4},
    "1.0R": {"right": 1.0},
    "0.5LR": {"left": 0.5, "right": 0.5},
}
HAND_LINK = "{side}_wrist_yaw_link"


def add_args(parser):
    parser.add_argument("--arm_mode", default="orig", choices=["orig", "fix", "rand"])
    parser.add_argument("--payload", default="none", choices=["none", *PAYLOADS])
    parser.add_argument("--vx", type=float, default=None, help="속도 고정 (m/s, 앞으로)")
    parser.add_argument("--rand_period", type=float, nargs=2, default=(1.0, 3.0), help="팔 목표 바꾸는 간격 (s)")
    parser.add_argument("--rand_frac", type=float, default=0.5, help="팔 목표 범위 = 기본 자세 ± frac × (관절 범위 / 2)")
    parser.add_argument("--rand_rate", type=float, default=1.5, help="팔 목표 변화 속도 제한 (rad/s)")
    parser.add_argument("--arm_pose", default="default", choices=["default", "tuck"], help="팔 고정 자세: default = 로봇 기본 (팔꿈치 0.6, 어깨 벌림 ±0.2) / tuck = 몸에 붙임 (어깨 벌림 0, 팔꿈치 1.0)")
    parser.add_argument("--fall_contact", default="torso", choices=["torso", "none"], help="넘어짐 종료: torso = 몸통 접촉 (G1 Rough 와 같게) / none = 기울기 · 골반 높이 판정만")
    parser.add_argument("--out_json", default=None)
    parser.add_argument("--tag", default=None)


def mod_cfg(env_cfg, a):
    """gym.make 전에 설정 바꾸기 (무게 · 속도 고정)."""
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg
    from fpm import mdp
    if a.payload != "none":
        for side, kg in PAYLOADS[a.payload].items():
            setattr(env_cfg.events, f"payload_{side}", EventTerm(
                func=mdp.randomize_rigid_body_mass, mode="startup",
                params={"asset_cfg": SceneEntityCfg("robot", body_names=HAND_LINK.format(side=side)),
                        "mass_distribution_params": (kg, kg), "operation": "add"}))
    if a.vx is not None:
        c = env_cfg.commands.base_velocity
        c.ranges.lin_vel_x = (a.vx, a.vx)
        c.ranges.lin_vel_y = (0.0, 0.0)
        c.ranges.ang_vel_z = (0.0, 0.0)
        c.ranges.heading = (0.0, 0.0)
        c.rel_standing_envs = 0.0
        c.rel_turning_envs = 0.0


class ArmOverride:
    """행동 처리 뒤 팔 관절 목표를 바깥 값으로 덮어씀."""

    def __init__(self, env, a):
        self.u = env.unwrapped
        self.a = a
        self.robot = self.u.scene["robot"]
        ids, names = self.robot.find_joints(ARM_REGEX)
        self.ids = torch.tensor(ids, device=self.u.device)
        self.names = names
        n = self.u.num_envs
        self.default = self.robot.data.default_joint_pos[:, self.ids].clone()
        if getattr(a, "arm_pose", "default") == "tuck":
            for k, nm in enumerate(names):
                if "shoulder_roll" in nm:
                    self.default[:, k] = 0.0
                elif "elbow" in nm:
                    self.default[:, k] = 1.0
        lim = self.robot.data.soft_joint_pos_limits[:, self.ids]
        self.lo, self.hi = lim[..., 0], lim[..., 1]
        self.target = self.default.clone()
        self.goal = self.default.clone()
        self.timer = torch.zeros(n, device=self.u.device)
        term = self.u.action_manager.get_term("joint_pos")
        self._orig_apply = term.apply_actions
        term.apply_actions = self._apply
        self.dt_phys = self.u.physics_dt
        self.step_dt = self.u.step_dt
        print(f"[fpm_mods] arm_mode={a.arm_mode} 팔 관절 {len(ids)}: {names}", flush=True)

    def on_step(self, dones=None):
        """정책 한 걸음마다 (env.step 전) 호출: rand 이면 목표 갱신."""
        if self.a.arm_mode != "rand":
            return
        if dones is not None:
            d = dones.view(-1).bool()
            self.target[d] = self.default[d]
            self.timer[d] = 0.0
        self.timer -= self.step_dt
        new = self.timer <= 0
        if new.any():
            k = int(new.sum())
            half = 0.5 * (self.hi[new] - self.lo[new])
            g = self.default[new] + self.a.rand_frac * half * (2 * torch.rand(k, len(self.ids), device=self.u.device) - 1)
            self.goal[new] = torch.max(torch.min(g, self.hi[new]), self.lo[new])
            p0, p1 = self.a.rand_period
            self.timer[new] = p0 + (p1 - p0) * torch.rand(k, device=self.u.device)
        step = self.a.rand_rate * self.step_dt
        self.target += torch.clamp(self.goal - self.target, -step, step)

    def _apply(self):
        self._orig_apply()
        if self.a.arm_mode == "fix":
            self.robot.set_joint_position_target(self.default, joint_ids=self.ids)
        elif self.a.arm_mode == "rand":
            self.robot.set_joint_position_target(self.target, joint_ids=self.ids)


def install(env, a):
    if a.arm_mode == "orig":
        return None
    return ArmOverride(env, a)


class StepCounter:
    """발 디딤 세기 (접촉 떨림 제거: 발이 MIN_AIR 걸음 (정책 걸음 0.02 s) 이상 떠 있다가 닿을 때만 1 걸음).
    계단 '한 칸당 걸음' 근사 = 디딤 수 × 디딤판 폭 / 명령 방향 이동 거리 (정확한 값은 고정 계단 걸음 진단에서)."""
    MIN_AIR = 4

    def __init__(self, env):
        self.u = env.unwrapped
        cs = self.u.scene.sensors["contact_forces"]
        self.cs = cs
        self.ids, _ = cs.find_bodies(".*ankle_roll.*")
        n = self.u.num_envs
        self.air = torch.zeros(n, len(self.ids), device=self.u.device)
        self.touch = torch.zeros(n, device=self.u.device)

    def update(self, dones=None):
        f = self.cs.data.net_forces_w[:, self.ids].norm(dim=-1) > 5.0
        land = f & (self.air >= self.MIN_AIR)
        self.touch += land.sum(dim=-1).float()
        self.air = torch.where(f, torch.zeros_like(self.air), self.air + 1)
        if dones is not None:
            d = dones.view(-1).bool()
            out = self.touch[d].clone()
            self.touch[d] = 0.0
            self.air[d] = 0.0
            return out
        return None
