"""fpm03 보폭 보상 (upstream 에는 걸음 · 공중시간 · 보폭 항이 없음)."""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg


def _moving(env, command_name, threshold=0.1):
    cmd = env.command_manager.get_command(command_name)
    return (torch.norm(cmd[:, :2], dim=1) > threshold).float()


def single_stance_time(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """한 발로 서 있는 시간 (최대 threshold s). 오래 한 발 = 박자가 느리고 보폭이 김. Isaac Lab feet_air_time_positive_biped 와 같은 식."""
    cs = env.scene.sensors[sensor_cfg.name]
    air = cs.data.current_air_time[:, sensor_cfg.body_ids]
    contact = cs.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact > 0.0
    t = torch.where(in_contact, contact, air)
    single = torch.sum(in_contact.int(), dim=1) == 1
    r = torch.min(torch.where(single.unsqueeze(-1), t, 0.0), dim=1)[0].clamp(max=threshold)
    return r * _moving(env, command_name)


def touchdown_count(env, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """이번 걸음에 땅에 닿은 발 수 (가중치 음수 = 디딤 한 번마다 벌점). 같은 속도에서 걸음 수를 줄이게 함."""
    cs = env.scene.sensors[sensor_cfg.name]
    first = cs.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    return first.float().sum(dim=1) * _moving(env, command_name)
