"""[fpm_omniact 복사본] upstream scripts/validate_locomotion.py + 팔 덮어쓰기 · 무게 · 속도 고정 · 디딤 세기 · JSON.
바뀐 곳은 # FPMO 표시. 계산식은 upstream 그대로."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-G1-Validate-Locomotion-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--num_steps", type=int, default=1100)
parser.add_argument("--save_results", action="store_true")
import fpm_mods  # FPMO
fpm_mods.add_args(parser)  # FPMO
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import os

import torch
from common import make_env_and_policy, terrain_column

from isaaclab_tasks.utils.hydra import hydra_task_config

from fpm.terrains import LOCOMOTION_TERRAIN_CATEGORY, LOCOMOTION_TERRAIN_NAMES, SPARSE_TERRAINS

STANDSTILL_THRESH = 0.1
MIN_FALL_TIME_S = 3.0


def _summary(acc, fell, names):
    a = [x for i in names for x in acc[i]]
    f = [x for i in names for x in fell[i]]
    return (100 * sum(a) / len(a), 100 * sum(f) / len(f), len(a)) if a else (float("nan"), float("nan"), 0)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    fpm_mods.mod_cfg(env_cfg, args_cli)  # FPMO
    env, policy, run_dir = make_env_and_policy(args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device)
    u = env.unwrapped
    n, dt, ep_len = u.num_envs, u.step_dt, u.max_episode_length_s

    arm = fpm_mods.install(env, args_cli)  # FPMO
    sc = fpm_mods.StepCounter(env)  # FPMO
    touches = {t: [] for t in LOCOMOTION_TERRAIN_NAMES}  # FPMO
    dists = {t: [] for t in LOCOMOTION_TERRAIN_NAMES}  # FPMO
    dones = None  # FPMO
    obs = env.get_observations()
    terrain = terrain_column(env).cpu()
    cmd = u.command_manager.get_command("base_velocity")[:, :2].clone()
    dist = torch.zeros(n, device=u.device)
    time = torch.zeros(n, device=u.device)
    acc = {t: [] for t in LOCOMOTION_TERRAIN_NAMES}
    fell = {t: [] for t in LOCOMOTION_TERRAIN_NAMES}

    for step in range(args_cli.num_steps):
        vel_b = u.scene["robot"].data.root_lin_vel_b[:, :2]
        cmd_mag = torch.norm(cmd, dim=-1)
        dist += (vel_b * cmd / cmd_mag.unsqueeze(-1).clamp(min=1e-6)).sum(dim=-1) * dt
        time += dt

        if arm is not None:  # FPMO
            arm.on_step(dones)
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        tch = sc.update(dones)  # FPMO

        done = dones.bool()
        tch_map = dict(zip(done.nonzero(as_tuple=False).squeeze(-1).tolist(), tch.tolist()))  # FPMO
        for i in done.nonzero(as_tuple=False).squeeze(-1).tolist():
            t_ep, mag = time[i].item(), cmd_mag[i].item()
            is_fall = t_ep < ep_len - 2 * dt
            if mag < STANDSTILL_THRESH or (is_fall and t_ep < MIN_FALL_TIME_S):
                continue
            acc[int(terrain[i])].append(min(1.0, max(0.0, dist[i].item() / (mag * ep_len))))
            touches[int(terrain[i])].append(tch_map[i]); dists[int(terrain[i])].append(dist[i].item())  # FPMO
            fell[int(terrain[i])].append(is_fall)
        dist[done] = 0.0
        time[done] = 0.0
        cmd[done] = u.command_manager.get_command("base_velocity")[done, :2]
        if (step + 1) % 100 == 0:
            print(f"[INFO] step {step + 1}/{args_cli.num_steps}  episodes {sum(len(v) for v in acc.values())}")

    print(f"\n{'terrain':<24}{'cat':<7}{'success %':>10}{'falls %':>9}{'n':>7}")
    for t, name in LOCOMOTION_TERRAIN_NAMES.items():
        s, f, k = _summary(acc, fell, [t])
        print(f"{name:<24}{LOCOMOTION_TERRAIN_CATEGORY[name]:<7}{s:>10.1f}{f:>9.1f}{k:>7}")
    groups = {
        "train (incl. flat)": [t for t, nm in LOCOMOTION_TERRAIN_NAMES.items() if LOCOMOTION_TERRAIN_CATEGORY[nm] != "ood"],
        "ood": [t for t, nm in LOCOMOTION_TERRAIN_NAMES.items() if LOCOMOTION_TERRAIN_CATEGORY[nm] == "ood"],
        "sparse": [t for t, nm in LOCOMOTION_TERRAIN_NAMES.items() if nm in SPARSE_TERRAINS],
        "all": list(LOCOMOTION_TERRAIN_NAMES),
    }
    print("-" * 57)
    for label, ids in groups.items():
        s, f, k = _summary(acc, fell, ids)
        print(f"{'[' + label + ']':<31}{s:>10.1f}{f:>9.1f}{k:>7}")

    # FPMO: 계단 한 칸당 걸음 (근사: 디딤 수 × 디딤판 폭 0.275 m / 명령 방향 이동 거리, 넘어지지 않은 에피소드만)
    import json
    res = {"tag": args_cli.tag, "arm_mode": args_cli.arm_mode, "payload": args_cli.payload, "vx": args_cli.vx,
           "checkpoint": args_cli.checkpoint, "terrains": {}, "groups": {}}
    for t, name in LOCOMOTION_TERRAIN_NAMES.items():
        s_, f_, k_ = _summary(acc, fell, [t])
        ok = [(c, d) for c, d, fl in zip(touches[t], dists[t], fell[t]) if not fl and d > 0.5]
        spm = sum(c for c, _ in ok) / max(1e-6, sum(d for _, d in ok)) if ok else float("nan")
        res["terrains"][name] = {"success": s_, "falls": f_, "n": k_, "touch_per_m": spm,
                                 "steps_per_stair_approx": spm * 0.275 if "stairs" in name else None}
        print(f"[FPMO] {name:<22} touch/m {spm:6.2f}" + (f"  steps/stair~ {spm*0.275:5.2f}" if "stairs" in name else ""))
    for label, ids in groups.items():
        s_, f_, k_ = _summary(acc, fell, ids)
        res["groups"][label] = {"success": s_, "falls": f_, "n": k_}
    if args_cli.out_json:
        json.dump(res, open(args_cli.out_json, "w"), indent=1)
        print(f"[FPMO] saved {args_cli.out_json}")
    if args_cli.save_results:
        path = os.path.join(run_dir, "locomotion_validation.pt")
        torch.save({"success": acc, "fell": fell, "terrain_names": LOCOMOTION_TERRAIN_NAMES}, path)
        print(f"[INFO] saved {path}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
