"""팔붙임 · 무작위 팔에서 어느 몸이 접촉 (> 1 N) 하는지 셈 (fpm03 v4 진단)."""
import argparse
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--task", default="FPMO-G1-ArmTuckOnly-v0"); p.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); app = AppLauncher(a).app
import gymnasium as gym, torch, collections
import fpm, fpmo  # noqa
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
cfg = parse_env_cfg(a.task, device="cuda:0", num_envs=64)
env = gym.make(a.task, cfg=cfg); env.reset()
u = env.unwrapped; cs = u.scene["contact_forces"]; names = cs.body_names
term = u.reward_manager.get_term_cfg("undesired_contacts"); ids = term.params["sensor_cfg"].body_ids
print("벌점 대상 몸:", [names[i] for i in ids] if not isinstance(ids, slice) else "all")
cnt = collections.Counter()
for t in range(a.steps):
    act = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    env.step(act)
    f = cs.data.net_forces_w.norm(dim=-1)  # (N, B)
    for b in (f > 1.0).float().mean(0).nonzero().flatten().tolist():
        cnt[names[b]] += float((f[:, b] > 1.0).float().mean())
for n, v in cnt.most_common(20): print(f"{n:30s} {v / a.steps:.3f}")
app.close()
