"""연결층 검증: Isaac 환경 (FPM-G1-Play-v0) 이 만든 정책 관측 · 행동과 fpmo.lowbody 가 같은 상태에서 만든 값을 비교."""
import argparse
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--steps", type=int, default=200); AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import gymnasium as gym
import numpy as np
import torch
import isaaclab.utils.math as mu
import fpm  # noqa
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from fpm.vecenv import FiniteRslRlVecEnvWrapper
from fpmo.lowbody import FpmLowerBody, POLICY_JOINTS

D = "/ws/data/ckpt/demo/"
cfg = parse_env_cfg("FPM-G1-Play-v0", device="cuda:0", num_envs=4)
cfg.log_dir = D; cfg.load_run_dir = D  # 디딤 예측기 = 데모 foot_model
cfg.scene.terrain.terrain_generator.num_rows = 3; cfg.scene.terrain.terrain_generator.num_cols = 3
env = FiniteRslRlVecEnvWrapper(gym.make("FPM-G1-Play-v0", cfg=cfg))
u = env.unwrapped
r, sc = u.scene["robot"], u.scene["height_scanner"]
assert list(r.joint_names) == POLICY_JOINTS, r.joint_names
lb = FpmLowerBody(D + "exported/policy.pt", D + "foot_model_29502.pt", device="cuda:0")
pol = torch.jit.load(D + "exported/policy.pt", map_location="cuda:0").eval()
obs = env.get_observations()
obs = obs["policy"] if not torch.is_tensor(obs) else obs
E = 0
md_obs, md_act = 0.0, 0.0
for t in range(a.steps):
    with torch.inference_mode():
        act = pol(obs)
    # 같은 상태로 연결층 계산 (env 0)
    d = r.data
    cmd = u.command_manager.get_command("base_velocity")[E].cpu().numpy()
    hm = (sc.data.pos_w[E, 2] - torch.nan_to_num(sc.data.ray_hits_w[E, :, 2], nan=0.0, posinf=0.0, neginf=0.0) - 0.5).cpu().numpy()
    def to_sensor(pb):
        fb = torch.zeros(2, 3, device=u.device); fb[:, :2] = torch.as_tensor(pb, device=u.device)
        fw = d.root_pos_w[E] + mu.quat_apply(d.root_quat_w[E].repeat(2, 1), fb)
        fs = mu.quat_apply(mu.quat_inv(sc.data.quat_w[E].repeat(2, 1)), fw - sc.data.pos_w[E])
        return fs[:, :2].cpu().numpy()
    lb.last_action = u.action_manager.action[E].cpu().numpy()
    lb.q0 = d.default_joint_pos[E].cpu().numpy()  # 평가 환경은 기본 자세를 ±0.01 흔듦 → 같은 값으로 비교
    tgt, o2 = lb.step(d.root_lin_vel_b[E].cpu().numpy(), d.root_ang_vel_b[E].cpu().numpy(), d.projected_gravity_b[E].cpu().numpy(),
                      cmd, d.joint_pos[E].cpu().numpy(), d.joint_vel[E].cpu().numpy(), hm, to_sensor)
    o1 = obs[E].cpu().numpy()
    md_obs = max(md_obs, float(np.abs(o1 - o2).max()))
    md_act = max(md_act, float(np.abs(lb.last_action - act[E].cpu().numpy()).max()))
    if t in (0, 1, 50, a.steps - 1):
        i = int(np.abs(o1 - o2).argmax())
        print(f"[LB] t={t} obs max diff {np.abs(o1-o2).max():.2e} (at {i}: env {o1[i]:.4f} vs lb {o2[i]:.4f}) act max diff {np.abs(lb.last_action - act[E].cpu().numpy()).max():.2e}", flush=True)
    obs, _, _, _ = env.step(act)
    obs = obs["policy"] if not torch.is_tensor(obs) else obs
print(f"[LB] DONE steps={a.steps} worst obs diff {md_obs:.2e} worst act diff {md_act:.2e}", flush=True)
env.close(); app.close()
