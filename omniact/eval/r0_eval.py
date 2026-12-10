"""[fpm_omniact 복사본] g1_walk_rl scripts/r0_eval.py (Isaac 계단 시험장) → 디딤예측 정책용.
바뀐 곳 (# FPMO): FPM 작업 · 디딤 예측기 · 팔 덮어쓰기 · 물건 · 넘어짐 종료 = 몸통 접촉 (G1 Rough 와 같게) ·
로봇 마찰 기본 = G1 Rough 기본 (0.8 / 0.6) · **계단 한 칸당 걸음** (계단 구간에서 디딤 수 / 지나간 칸 수, 디딤판 폭 = --step_width).
"""
"""R0 — 공개 보행 정책 시험장: 지형(평지 · 오르막 계단 · 내리막 계단, 단 높이별)마다 넘어짐 · 통과 · 속도 추종 오차.

한 프로세스에서 지형 칸을 열(column) 하나씩 다른 지형으로 만든다 (curriculum 생성기 + 행 1 개 = 열마다 지형 종류 고정).
로봇은 칸 가운데 평판에서 출발해 정해진 전진 속도로 무작위 방향으로 걷는다.
  pyramid_stairs (가운데가 높음)          -> 걸어 나가면 **내리막**
  inverted_pyramid_stairs (가운데가 낮음) -> 걸어 나가면 **오르막**
첫 episode 만 센다 (넘어져 reset 되면 그 env 는 거기서 끝).

사용 (run_isaac.sh 로, cwd /ws/data):
  GPU=1 bash run_isaac.sh r0_eval.py --task Isaac-Velocity-Rough-G1-Play-v0 --checkpoint ckpt_conv/Isaac-Velocity-Rough-G1-v0.pt --out results/r0_g1_rough.json --headless
"""
import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

sys.path.insert(0, '/workspace/isaaclab/scripts/reinforcement_learning/rsl_rl')

p = argparse.ArgumentParser()
p.add_argument('--task', default='FPM-G1-Play-v0')  # FPMO
p.add_argument('--checkpoint', required=True)  # FPMO
import fpm_mods  # FPMO
fpm_mods.add_args(p)  # FPMO
p.add_argument('--envs_per_terrain', type=int, default=32)
p.add_argument('--vx_cmd', dest='vx_r0', type=float, default=0.5, help='전진 명령 m/s (RBQ 데이터 걷기 fwd_speed 0.5 와 같게)')
p.add_argument('--episode_s', type=float, default=14.0)
p.add_argument('--heights', type=str, default='0.10,0.15,0.20', help='단 높이 m')
p.add_argument('--step_width', type=float, default=0.30, help='단 너비(디딤판) m')
p.add_argument('--cmd_mode', default='cont', choices=['cont', 'stopgo', 'stopgo_turn'],
               help='cont = 계속 전진 / stopgo = 노은역 규칙처럼 0.25 m 전진 + 0.1 s 멈춤 반복 / stopgo_turn = 거기에 3 동작마다 15° 제자리 회전 (좌우 번갈아)')
p.add_argument('--out', required=True)
p.add_argument('--friction', type=float, default=None, help='바닥 마찰 f (없으면 원래 설정). 지정하면 실제 마찰 = 정지 f · 미끄럼 0.8 f (로봇 1.0/0.8 × 바닥 f, multiply)')
p.add_argument('--video', action='store_true')
p.add_argument('--video_length', type=int, default=500)
AppLauncher.add_app_launcher_args(p)
args, hydra_args = p.parse_known_args()
if args.video:
    args.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.terrains as T  # noqa: E402
import isaaclab_tasks  # noqa: F401,E402
import fpm  # noqa: F401,E402  FPMO
import fpmo  # noqa: F401,E402  FPMO (fpm03 과제 · Dex3 몸)
from fpm.vecenv import FiniteRslRlVecEnvWrapper  # noqa: E402  FPMO
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
import importlib.metadata as md  # noqa: E402


def terrain_cfg(heights, step_width):
    subs, names = {}, []
    subs['flat'] = T.MeshPlaneTerrainCfg(proportion=1.0)
    names.append('flat')
    for h in heights:
        n = f'down_{h:.2f}'
        subs[n] = T.MeshPyramidStairsTerrainCfg(proportion=1.0, step_height_range=(h, h), step_width=step_width,
                                                platform_width=3.0, border_width=1.0, holes=False)
        names.append(n)
        n = f'up_{h:.2f}'
        subs[n] = T.MeshInvertedPyramidStairsTerrainCfg(proportion=1.0, step_height_range=(h, h), step_width=step_width,
                                                        platform_width=3.0, border_width=1.0, holes=False)
        names.append(n)
    gen = T.TerrainGeneratorCfg(size=(12.0, 12.0), border_width=20.0, num_rows=1, num_cols=len(names),
                                horizontal_scale=0.1, vertical_scale=0.005, slope_threshold=0.75,
                                use_cache=False, curriculum=True, sub_terrains=subs)
    return gen, names


@hydra_task_config(args.task, 'rsl_rl_cfg_entry_point')
def main(env_cfg, agent_cfg):
    run_dir = os.path.dirname(os.path.abspath(args.checkpoint))  # FPMO
    env_cfg.log_dir = run_dir
    env_cfg.load_run_dir = run_dir
    args.vx = None  # FPMO: fpm_mods 의 속도 고정은 안 씀 (아래 r0 방식)
    fpm_mods.mod_cfg(env_cfg, args)  # FPMO 물건
    from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm  # FPMO
    from fpm import mdp as fmdp  # FPMO
    env_cfg.terminations.bad_orientation = None  # FPMO
    if args.fall_contact == 'torso':  # FPMO (팔 무작위면 팔-몸통 자기 접촉이 몸통 접촉으로 잡혀 none 으로)
        env_cfg.terminations.base_contact = DoneTerm(func=fmdp.illegal_contact, params={'sensor_cfg': SceneEntityCfg('contact_forces', body_names='torso_link'), 'threshold': 1.0})  # FPMO
    env_cfg.events.physics_material.params['static_friction_range'] = (0.8, 0.8)  # FPMO G1 Rough 기본
    env_cfg.events.physics_material.params['dynamic_friction_range'] = (0.6, 0.6)  # FPMO
    env_cfg.events.add_base_mass = None  # FPMO
    env_cfg.events.reset_base.params['velocity_range'] = {k: (0.0, 0.0) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')}  # FPMO
    heights = [float(x) for x in args.heights.split(',')]
    gen, names = terrain_cfg(heights, args.step_width)
    n_ter = len(names)
    env_cfg.scene.num_envs = args.envs_per_terrain * n_ter
    env_cfg.scene.terrain.terrain_type = 'generator'
    env_cfg.scene.terrain.terrain_generator = gen
    env_cfg.scene.terrain.max_init_terrain_level = 0
    if hasattr(env_cfg, 'curriculum') and hasattr(env_cfg.curriculum, 'terrain_levels'):
        env_cfg.curriculum.terrain_levels = None
    env_cfg.episode_length_s = args.episode_s
    if args.friction is not None:
        import isaaclab.sim as sim_utils
        env_cfg.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(friction_combine_mode='multiply', restitution_combine_mode='multiply',
                                                                               static_friction=args.friction, dynamic_friction=args.friction)
        env_cfg.events.physics_material.params['static_friction_range'] = (1.0, 1.0)
        env_cfg.events.physics_material.params['dynamic_friction_range'] = (0.8, 0.8)
    c = env_cfg.commands.base_velocity
    c.heading_command = False
    c.rel_standing_envs = 0.0
    c.rel_heading_envs = 0.0
    c.resampling_time_range = (1e6, 1e6)
    c.ranges.lin_vel_x = (args.vx_r0, args.vx_r0)
    c.ranges.lin_vel_y = (0.0, 0.0)
    c.ranges.ang_vel_z = (0.0, 0.0)
    if getattr(env_cfg.events, 'push_robot', None) is not None:
        env_cfg.events.push_robot = None
    env_cfg.seed = 0

    env = gym.make(args.task, cfg=env_cfg, render_mode='rgb_array' if args.video else None)
    if args.video:
        env = gym.wrappers.RecordVideo(env, video_folder=os.path.splitext(args.out)[0] + '_video',
                                       step_trigger=lambda s: s == 0, video_length=args.video_length, disable_logger=True)
    env = FiniteRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)  # FPMO
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    robot = u.scene['robot']
    N = u.num_envs
    ttype = u.scene.terrain.terrain_types.clone()  # 열 번호 = 지형 종류
    origin = u.scene.env_origins.clone()
    alive = torch.ones(N, dtype=torch.bool, device=u.device)
    fell = torch.zeros(N, dtype=torch.bool, device=u.device)
    timeout = torch.zeros(N, dtype=torch.bool, device=u.device)
    dist = torch.zeros(N, device=u.device)
    dz = torch.zeros(N, device=u.device)
    verr_sum = torch.zeros(N, device=u.device)
    nstep = torch.zeros(N, device=u.device)
    z0 = robot.data.root_pos_w[:, 2].clone()  # 출발 높이 (오르내린 높이 = 끝 z - z0)
    arm = fpm_mods.install(env, args)  # FPMO
    sc = fpm_mods.StepCounter(env)  # FPMO
    stair_len0 = (12.0 - 3.0) / 2 - 1.0
    touch_st = torch.zeros(N, device=u.device)  # FPMO 계단 구간 디딤 수
    obs = env.get_observations()
    T_steps = int(args.episode_s / u.step_dt) + 2
    cmd_term = u.command_manager.get_term('base_velocity')
    n_fwd, n_turn, n_set = int(round(0.25 / args.vx_r0 / u.step_dt)), int(round(math.radians(15) / 0.75 / u.step_dt)), int(round(0.1 / u.step_dt))
    sched = []  # 한 주기 명령 [(vx, wz, steps)]
    if args.cmd_mode == 'stopgo':
        sched = [(args.vx_r0, 0, n_fwd), (0, 0, n_set)]
    elif args.cmd_mode == 'stopgo_turn':
        sched = [(args.vx_r0, 0, n_fwd), (0, 0, n_set)] * 3 + [(0, 0.75, n_turn), (0, 0, n_set)] + [(args.vx_r0, 0, n_fwd), (0, 0, n_set)] * 3 + [(0, -0.75, n_turn), (0, 0, n_set)]
    flat = [(vx_, wz_) for vx_, wz_, n_ in sched for _ in range(n_)]
    for it in range(T_steps):
        if flat:
            vx_, wz_ = flat[it % len(flat)]
            cmd_term.vel_command_b[:, 0] = vx_
            cmd_term.vel_command_b[:, 1] = 0.0
            cmd_term.vel_command_b[:, 2] = wz_
        pos = robot.data.root_pos_w
        d = torch.linalg.norm((pos - origin)[:, :2], dim=1)
        dist = torch.where(alive, d, dist)
        dz = torch.where(alive, pos[:, 2] - z0, dz)
        verr = (robot.data.root_lin_vel_b[:, 0] - cmd_term.vel_command_b[:, 0]).abs()
        verr_sum += torch.where(alive, verr, torch.zeros_like(verr))
        nstep += alive.float()
        if arm is not None:  # FPMO
            arm.on_step(None)
        t_prev = sc.touch.clone()  # FPMO
        with torch.inference_mode():
            obs, _, dones, extras = env.step(policy(obs))
            if hasattr(policy, 'reset'):
                policy.reset(dones)
        sc.update(None)  # FPMO
        on_st = alive & (d >= 1.5) & (d <= 1.5 + stair_len0)
        touch_st += torch.where(on_st, sc.touch - t_prev, torch.zeros_like(touch_st))
        tm = u.termination_manager
        to = tm.time_outs
        term = tm.terminated
        fell |= alive & term
        timeout |= alive & to & ~term
        alive &= ~dones.bool()
        if not alive.any():
            break

    stair_len = (12.0 - 3.0) / 2 - 1.0  # 평판 끝 ~ 칸 테두리 (계단 구간 길이, m)
    rows = []
    for i, n in enumerate(names):
        m = ttype == i
        k = int(m.sum())
        passed = m & ~fell & (dist >= 1.5 + stair_len)
        trav = (dist.clamp(min=1.5, max=1.5 + stair_len) - 1.5)  # FPMO 계단 구간 지나간 거리
        mm = m & ~fell & (trav > 1.0)
        spst = float(touch_st[mm].sum() / (trav[mm].sum() / args.step_width).clamp(min=1e-6)) if (n != 'flat' and int(mm.sum()) > 0) else None
        rows.append(dict(terrain=n, n=k, steps_per_stair=spst, fall_rate=float((fell & m).sum()) / k,
                         pass_rate=float(passed.sum()) / k,
                         mean_dist_m=float(dist[m].mean()), mean_dz_m=float(dz[m].mean()),
                         mean_vx_err=float((verr_sum[m] / nstep[m].clamp(min=1)).mean())))
    res = dict(tag=args.tag, arm_mode=args.arm_mode, payload=args.payload, cmd_mode=args.cmd_mode, task=args.task, checkpoint=args.checkpoint, vx=args.vx_r0, episode_s=args.episode_s,
               step_width=args.step_width, stair_len_m=stair_len, rows=rows)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    for r in rows:
        print('R0ROW', json.dumps(r))
    env.close()


if __name__ == '__main__':
    main()
    app.close()
