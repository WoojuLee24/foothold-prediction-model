"""fpm03 환경: upstream FpmEnvCfg 를 이어받아 (upstream 코드는 그대로) 아래만 바꿈.
  1. 팔 14 = 바깥 (ArmExternalJointPositionAction): 기본 · 팔붙임 · 무작위. 팔 자세 벌점 (joint_deviation_arms) 뺌.
  2. 손목 끝 링크에 물건 무게 0~payload_max kg (양손 따로, 시작 때 env 마다).
  3. 보폭 보상: 한 발 서기 시간 (+) · 디딤 횟수 (−). 움직이라는 명령일 때만.
  4. (Dex3) 몸 = G1 29dof + Dex3 손 (GR00T WBC 자산), 손가락 14 는 PD 로 0 고정 · 관측/행동에서 뺌 (정책 입출력 29 관절 그대로).
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from fpm import mdp
from fpm.assets import G1_CFG
from fpm.env_cfg import FEET_CONTACT, FpmEnvCfg, FpmEnvCfg_PLAY

from . import rewards as R
from .arm_action import ArmExternalJointPositionActionCfg

BODY_JOINTS = [
    ".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_hip_yaw_joint", ".*_knee_joint", ".*_ankle_pitch_joint", ".*_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    ".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint",
    ".*_wrist_roll_joint", ".*_wrist_pitch_joint", ".*_wrist_yaw_joint",
]
DEX3_USD = os.environ.get("FPMO_DEX3_USD", "/ws/data/assets/g1_wbc/g1_29dof_with_hand.usd")
HAND_JOINTS = [".*_hand_.*_joint"]


def apply_fpmo(cfg, payload_max=1.0, stance_w=0.5, stance_thr=0.5, touch_w=-3.0, arm_probs=(0.2, 0.2), rand_frac_max=0.5):
    a = cfg.actions.joint_pos
    cfg.actions.joint_pos = ArmExternalJointPositionActionCfg(
        asset_name=a.asset_name, joint_names=a.joint_names, scale=a.scale, use_default_offset=a.use_default_offset,
        mode_probs=arm_probs, rand_frac_max=rand_frac_max)
    cfg.rewards.joint_deviation_arms = None
    # 고침 (v4, 12-10): 팔이 바깥 목표로 움직이면 팔 · 손이 몸통에 닿는 걸 정책이 피할 수 없음 (팔붙임은 늘 닿음).
    # upstream '발 아닌 몸 접촉' 벌점 (−1 × 닿은 몸 수) 이 피할 수 없는 상시 벌점이 되어, 일찍 넘어지는 게 유리해짐
    # (03y: 팔붙임만 = 접촉 −0.58 · 넘어짐 0.50, 기본만 = −0.05 · 0.06). → 팔 · 손 · 몸통 링크를 접촉 벌점에서 뺌.
    #  (넘어짐은 기울기 종료 −20 이 그대로 막음. 골반 · 다리 · 허리 링크 접촉 벌점은 그대로)
    cfg.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
        "contact_forces", body_names="^(?!.*(ankle|shoulder|elbow|wrist|hand|torso)).*$")
    if payload_max > 0:
        cfg.events.payload = EventTerm(
            func=mdp.randomize_rigid_body_mass, mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_wrist_yaw_link"),
                    "mass_distribution_params": (0.0, payload_max), "operation": "add"})
    if stance_w:
        cfg.rewards.single_stance = RewTerm(func=R.single_stance_time, weight=stance_w,
                                            params={"command_name": "base_velocity", "threshold": stance_thr, "sensor_cfg": FEET_CONTACT})
    if touch_w:
        cfg.rewards.touchdown = RewTerm(func=R.touchdown_count, weight=touch_w,
                                        params={"command_name": "base_velocity", "sensor_cfg": FEET_CONTACT})


def apply_dex3(cfg):
    sp = G1_CFG.spawn
    robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot.spawn = sim_utils.UsdFileCfg(usd_path=DEX3_USD, activate_contact_sensors=True,
                                       rigid_props=sp.rigid_props, articulation_props=sp.articulation_props)
    acts = dict(robot.actuators)
    acts["hands"] = ImplicitActuatorCfg(joint_names_expr=HAND_JOINTS, effort_limit_sim=5.0, velocity_limit_sim=10.0,
                                        stiffness=5.0, damping=0.5, armature=0.001)
    robot.actuators = acts
    cfg.scene.robot = robot
    cfg.actions.joint_pos.joint_names = BODY_JOINTS
    for gname in ("policy", "critic", "system_state"):
        g = getattr(cfg.observations, gname)
        for t in ("joint_pos", "joint_vel"):
            getattr(g, t).params["asset_cfg"] = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
    cfg.events.default_joint_pos_offset.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
    cfg.rewards.stand_still.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
    # 손가락이 몸 아닌 곳 접촉 벌점 · 기울기 판정은 upstream 그대로 (손 링크도 '발 아닌 몸' 으로 셈)


@configclass
class FpmoArmEnvCfg(FpmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_fpmo(self)


@configclass
class FpmoArmEnvCfg_PLAY(FpmEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        apply_fpmo(self, payload_max=0.0)


@configclass
class FpmoArmNoStrideEnvCfg(FpmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_fpmo(self, stance_w=0.0, touch_w=0.0)


@configclass
class FpmoDex3ArmEnvCfg(FpmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_dex3(self)
        apply_fpmo(self)


@configclass
class FpmoDex3EnvCfg_PLAY(FpmEnvCfg_PLAY):
    """Dex3 몸 평가용: 팔은 평가 도구 (fpm_mods) 가 덮어쓰므로 upstream 행동 그대로, 몸만 바꿈."""
    def __post_init__(self):
        super().__post_init__()
        apply_dex3(self)


@configclass
class FpmoArmStrongEnvCfg(FpmEnvCfg):
    """보폭 보상 2 배 (한 발 서기 +1.0 · 디딤 −6)."""
    def __post_init__(self):
        super().__post_init__()
        apply_fpmo(self, stance_w=1.0, touch_w=-6.0)


@configclass
class FpmoArmOnlyEnvCfg(FpmEnvCfg):
    """원인 찾기: 팔 바깥만 (물건 · 보폭 보상 없음)."""
    def __post_init__(self):
        super().__post_init__()
        apply_fpmo(self, payload_max=0.0, stance_w=0.0, touch_w=0.0)


@configclass
class FpmoStrideOnlyEnvCfg(FpmEnvCfg):
    """원인 찾기: 보폭 보상만 (팔은 정책 · 물건 없음)."""
    def __post_init__(self):
        super().__post_init__()
        self.rewards.single_stance = RewTerm(func=R.single_stance_time, weight=0.5,
                                             params={"command_name": "base_velocity", "threshold": 0.5, "sensor_cfg": FEET_CONTACT})
        self.rewards.touchdown = RewTerm(func=R.touchdown_count, weight=-3.0,
                                         params={"command_name": "base_velocity", "sensor_cfg": FEET_CONTACT})


@configclass
class FpmoArmDefaultOnlyEnvCfg(FpmEnvCfg):
    """원인 찾기 2: 팔 바깥이지만 늘 기본 자세 (물리로는 upstream 과 거의 같음) → 무너지면 장치 문제."""
    def __post_init__(self):
        super().__post_init__()
        apply_fpmo(self, payload_max=0.0, stance_w=0.0, touch_w=0.0, arm_probs=(1.0, 0.0))


@configclass
class FpmoArmTuckOnlyEnvCfg(FpmEnvCfg):
    """원인 찾기 2: 늘 팔붙임."""
    def __post_init__(self):
        super().__post_init__()
        apply_fpmo(self, payload_max=0.0, stance_w=0.0, touch_w=0.0, arm_probs=(0.0, 1.0))


@configclass
class FpmoArmRandOnlyEnvCfg(FpmEnvCfg):
    """원인 찾기 2: 늘 무작위 (±25 % 까지)."""
    def __post_init__(self):
        super().__post_init__()
        apply_fpmo(self, payload_max=0.0, stance_w=0.0, touch_w=0.0, arm_probs=(0.0, 0.0), rand_frac_max=0.25)
