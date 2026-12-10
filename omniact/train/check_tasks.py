"""과제 확인: 관절 순서 · 관측 크기 (upstream 29dof vs Dex3 몸)."""
import argparse
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--tasks", default="FPMO-G1Dex3-Play-v0"); AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import gymnasium as gym
import fpmo  # noqa
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
for tid in a.tasks.split(","):
    cfg = parse_env_cfg(tid, device="cuda:0", num_envs=2)
    env = gym.make(tid, cfg=cfg)
    u = env.unwrapped
    t = u.action_manager.get_term("joint_pos")
    r = u.scene["robot"]
    print(f"[CHK] {tid} num_joints={r.num_joints} act_dim={t.action_dim} act_joints={[r.joint_names[i] for i in (t._joint_ids if not isinstance(t._joint_ids, slice) else range(r.num_joints))]}", flush=True)
    print(f"[CHK] {tid} obs dims={ {k: tuple(v) for k, v in u.observation_manager.group_obs_dim.items()} } mass={float(r.data.default_mass[0].sum()):.2f}", flush=True)
    env.close()
app.close()
