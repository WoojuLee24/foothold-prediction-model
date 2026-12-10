"""fpm_omniact 과제 (fpm03): upstream fpm 과제를 감싸서 등록."""
import gymnasium as gym

import fpm  # noqa: F401  (upstream 과제 · 행동자 설정)

_AGENT = "fpm.agents.rsl_rl_ppo_cfg:FpmPPORunnerCfg"
for task_id, cfg in (
    ("FPMO-G1-Arm-v0", "FpmoArmEnvCfg"),
    ("FPMO-G1-Arm-Play-v0", "FpmoArmEnvCfg_PLAY"),
    ("FPMO-G1-ArmNoStride-v0", "FpmoArmNoStrideEnvCfg"),
    ("FPMO-G1-ArmStrong-v0", "FpmoArmStrongEnvCfg"),
    ("FPMO-G1-ArmOnly-v0", "FpmoArmOnlyEnvCfg"),
    ("FPMO-G1-StrideOnly-v0", "FpmoStrideOnlyEnvCfg"),
    ("FPMO-G1-ArmDefOnly-v0", "FpmoArmDefaultOnlyEnvCfg"),
    ("FPMO-G1-ArmTuckOnly-v0", "FpmoArmTuckOnlyEnvCfg"),
    ("FPMO-G1-ArmRandOnly-v0", "FpmoArmRandOnlyEnvCfg"),
    ("FPMO-G1Dex3-Arm-v0", "FpmoDex3ArmEnvCfg"),
    ("FPMO-G1Dex3-Play-v0", "FpmoDex3EnvCfg_PLAY"),
):
    gym.register(id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{cfg}", "rsl_rl_cfg_entry_point": _AGENT})

# upstream 고침 (감싸기): 디딤 예측기 빈 입력 크기를 '관절 전체 수' 대신 system_state 관측 크기로 (Dex3 몸 = 관절 43, 상태는 몸 29 기준 70).
import torch as _torch
from fpm.mdp import observations as _obs

_orig_predict = _obs._predict_footholds


def _predict_footholds(env, use_model, bootstrap_footholds):
    if use_model:
        om = getattr(env, "observation_manager", None)
        cached = getattr(om, "_obs_buffer", None)
        if not (cached is not None and "system_state" in cached):
            # 관측 관리자가 아직 없을 때 (첫 계산) = 모델 입력 크기로 빈 상태
            state = _torch.zeros(env.num_envs, _obs._STATE.model.in_mean.numel(), device=env.device)
            with _torch.inference_mode():
                return _obs._STATE.model(state).view(env.num_envs, 2, 2)
    return _orig_predict(env, use_model, bootstrap_footholds)


_obs._predict_footholds = _predict_footholds
