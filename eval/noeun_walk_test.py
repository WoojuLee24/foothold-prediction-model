"""[fpm_omniact 복사본] g1_walk_rl scripts/noeun_walk_test.py → 디딤예측 (FPM) 정책용.
바뀐 곳 (# FPMO): 작업 = FPM-G1-Play-v0 · 디딤 예측기 불러오기 (가중치 폴더의 foot_model_*.pt) · FiniteRslRlVecEnvWrapper ·
팔 덮어쓰기 (--arm_mode) · 물건 (--payload, 손목 끝 링크 무게) · 37dof 손가락 --hold 제거 ·
비교 맞춤: 넘어짐 종료 = G1 Rough 와 같은 몸통 (torso_link) 접촉 (FPM 기본 기울기 40° 종료는 끔, 기울기는 스크립트의 60° 판정),
로봇 마찰 = Isaac Lab 공개 G1 Rough 기본 (정지 0.8 · 미끄럼 0.6, 노은역 지형 0.5 와 평균). 경로 규칙 · 판정은 그대로.
"""
"""R0-노은역 — Isaac Lab 보행 정책 (G1 · H1) 으로 노은역 평가 경로를 RBQ 와 같은 규칙으로 걷는다.

경로 · 규칙은 RBQ 걷기 (walk_rbq_worker.py, t12v3 평가 후보 192 경로) 와 같게:
  경유점 방향이 12° 넘게 어긋나면 15° 회전 (0.75 rad/s), 아니면 0.25 m 전진 (0.5 m/s) · 동작 사이 0.1 s 멈춤 ·
  다음 경유점 = 0.15 m 안 · 좁은 곳(narrow_wp)에서는 걸으면서 방향 보정 (gain 1.5) · 최대 600 동작.
  (RBQ 의 끝에서 목표 쪽으로 돌기 end_face 는 하지 않는다 = 걷기 안정성만 본다)
성공 = 안 넘어짐 + 마지막 경유점 0.5 m 안. 넘어짐 = 몸통 접촉 종료 · 기울기 > 60° · 골반이 발밑 경유점 높이 + fall_h 보다 낮음.

로봇 하나 = 경로 하나 (192 env 를 한 장면에 동시에, env 끼리는 충돌 안 함).
height scan: 원래 정책은 몸통 +20 m 에서 아래로 쏜다 → 역 천장에 맞는다. 쏘는 높이만 +0.5 m 로 내리고
관측 식(몸통 z - 맞은 점 z - 0.5)은 쏘는 높이와 무관해서 그대로다.

사용 (run_isaac.sh, cwd /ws/data):
  GPU=1 bash run_isaac.sh noeun_walk_test.py --task Isaac-Velocity-Rough-G1-Play-v0 --checkpoint ckpt_conv/Isaac-Velocity-Rough-G1-v0.pt --out results/noeun_G1_Rough.json --headless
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
p.add_argument('--episodes_json', default='/ws/data/assets/eps_face_g0.json')
p.add_argument('--terrain_usd', default='/ws/data/assets/noeun_collision_phys.usd')
p.add_argument('--max_eps', type=int, default=0)
p.add_argument('--keys', default='', help='쉼표로 key 몇 개만')
p.add_argument('--fwd_speed', type=float, default=0.5)
p.add_argument('--turn_speed', type=float, default=0.75)
p.add_argument('--turn_threshold_deg', type=float, default=12.0)
p.add_argument('--steer_gain', type=float, default=1.5)
p.add_argument('--settle_s', type=float, default=0.1)
p.add_argument('--warmup_s', type=float, default=1.0)
p.add_argument('--max_actions', type=int, default=600)
p.add_argument('--spawn_h', type=float, default=None, help='바닥 위 골반 스폰 높이 (기본 = 로봇 init z)')
p.add_argument('--fall_h', type=float, default=0.2, help='골반 높이 (발밑 바닥 기준) 가 이보다 낮으면 넘어짐')
p.add_argument('--fall_tilt_deg', type=float, default=60.0)
p.add_argument('--scan_up', type=float, default=0.5, help='height scan 을 몸통 위 몇 m 에서 쏠지')
p.add_argument('--stair_mode', default='none', choices=['none', 'straight'],
               help='straight = 계단 구간(경유점 기울기 > 0.2)을 시작~끝 직선으로 바꾸고, 계단 위에서는 제자리 회전 · 멈춤 없이 걸으면서 방향 보정. '
                    '계단 들어가기 전 경유점에서 방향을 align_deg 안으로 맞춘다')
p.add_argument('--align_deg', type=float, default=4.0)
p.add_argument('--follow', default='discrete', choices=['discrete', 'smooth'],
               help='smooth = 멈춤 없이 계속 걷는 경로 따라가기: 0.6 m 앞 점을 향해 조향. 계단 위에서는 회전 속도 ±stair_wz 로 제한 (제자리 회전 없음). '
                    '평지에서 방향이 40° 넘게 틀리면 제자리 회전')
p.add_argument('--v_flat', type=float, default=0.5)
p.add_argument('--v_stair', type=float, default=0.4)
p.add_argument('--stair_wz', type=float, default=0.3)
p.add_argument('--lookahead', type=float, default=0.6)
p.add_argument('--multifloor_only', action='store_true')
p.add_argument('--out', required=True)
p.add_argument('--seed', type=int, default=0, help='환경 시드 (평가 흔들림 측정용)')
p.add_argument('--start_jitter_m', type=float, default=0.0, help='출발 위치 xy 를 ±이 값(m) 안에서 무작위로 (0 = 끔, 기존과 같음)')
p.add_argument('--start_jitter_deg', type=float, default=0.0, help='출발 방향을 ±이 값(도) 안에서 무작위로 (0 = 끔)')
p.add_argument('--video', action='store_true')
p.add_argument('--video_length', type=int, default=1500)
p.add_argument('--cam', default='fixed', choices=['fixed', 'follow'], help='영상 카메라: fixed = 월드 축 고정 오프셋 / follow = 로봇 진행 방향 뒤에서 따라감 (벽 가림 줄임)')  # FPMO
p.add_argument('--cam_dist', type=float, default=1.8)  # FPMO
p.add_argument('--cam_h', type=float, default=1.3, help='카메라 높이 (골반 기준 m)')  # FPMO
p.add_argument('--cam_side_deg', type=float, default=35.0, help='뒤에서 옆으로 돌린 각 (도)')  # FPMO
p.add_argument('--video_key', default='', help='영상 카메라가 따라갈 경로 key (없으면 첫 경로)')
AppLauncher.add_app_launcher_args(p)
args, hydra_args = p.parse_known_args()
if args.video:
    args.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
import fpm  # noqa: F401,E402  FPMO (FPM 작업 등록)
import fpmo  # noqa: F401,E402  FPMO (fpm03 과제 · Dex3 몸)
from fpm.vecenv import FiniteRslRlVecEnvWrapper  # noqa: E402  FPMO
import importlib.metadata as md  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402

FWD, TURN = 0.25, math.radians(15.0)


@hydra_task_config(args.task, 'rsl_rl_cfg_entry_point')
def main(env_cfg, agent_cfg):
    run_dir = os.path.dirname(os.path.abspath(args.checkpoint))  # FPMO: 디딤 예측기 = 가중치 폴더의 foot_model_*.pt
    env_cfg.log_dir = run_dir
    env_cfg.load_run_dir = run_dir
    fpm_mods.mod_cfg(env_cfg, args)  # FPMO 물건
    from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm  # FPMO
    from fpm import mdp as fmdp  # FPMO
    env_cfg.terminations.bad_orientation = None  # FPMO: 기울기는 스크립트 60° 판정
    if args.fall_contact == 'torso':  # FPMO (팔 무작위면 팔-몸통 자기 접촉이 몸통 접촉으로 잡혀 none 으로)
        env_cfg.terminations.base_contact = DoneTerm(func=fmdp.illegal_contact, params={'sensor_cfg': SceneEntityCfg('contact_forces', body_names='torso_link'), 'threshold': 1.0})  # FPMO: G1 Rough 와 같게
    env_cfg.events.physics_material.params['static_friction_range'] = (0.8, 0.8)  # FPMO
    env_cfg.events.physics_material.params['dynamic_friction_range'] = (0.6, 0.6)  # FPMO
    env_cfg.events.add_base_mass = None  # FPMO: 평가는 질량 무작위 없음
    env_cfg.curriculum.gravity_offset_level = None  # FPMO: USD 지형엔 terrain_levels 없음 (Play 에선 기록용 항목)
    spec = json.load(open(args.episodes_json))
    eps = spec['episodes']
    if args.keys:
        ks = set(args.keys.split(','))
        eps = [e for e in eps if e['key'] in ks]
    if args.multifloor_only:
        eps = [e for e in eps if 'multifloor' in e['key']]
    if args.max_eps:
        eps = eps[:args.max_eps]
    N = len(eps)

    env_cfg.scene.num_envs = N
    env_cfg.scene.env_spacing = 2.0
    t = env_cfg.scene.terrain
    t.terrain_type = 'usd'
    t.usd_path = args.terrain_usd
    t.terrain_generator = None
    t.max_init_terrain_level = None
    if hasattr(env_cfg, 'curriculum') and hasattr(env_cfg.curriculum, 'terrain_levels'):
        env_cfg.curriculum.terrain_levels = None
    # height scan 쏘는 높이 (천장 피하기) — 관측값은 그대로 되게 offset 보정
    hs = getattr(env_cfg.scene, 'height_scanner', None)
    if hs is not None:
        old_z = hs.offset.pos[2]
        hs.offset.pos = (hs.offset.pos[0], hs.offset.pos[1], args.scan_up)
        # 관측 = 몸통 z - 맞은 점 z - 0.5 (Isaac Lab mdp.height_scan: pos_w 는 몸통, cfg.offset 은 광선 시작점에만 더해짐)
        # -> 쏘는 높이를 바꿔도 관측 식은 같다. 보정하지 않는다.
        print(f'[noeun] height scan ray start z {old_z} -> {args.scan_up} (관측 식 그대로)', flush=True)
    env_cfg.episode_length_s = 1e5
    c = env_cfg.commands.base_velocity
    c.heading_command = False
    c.rel_standing_envs = 0.0
    c.rel_heading_envs = 0.0
    c.resampling_time_range = (1e9, 1e9)
    if getattr(env_cfg.events, 'push_robot', None) is not None:
        env_cfg.events.push_robot = None
    rb = env_cfg.events.reset_base  # reset 위치 = env origin 그대로 (origin 을 경로 출발점으로 바꾼다), 방향은 아래에서 씀
    rb.params['pose_range'] = {k: (0.0, 0.0) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')}
    rb.params['velocity_range'] = {k: (0.0, 0.0) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')}
    env_cfg.seed = args.seed
    init_z = float(env_cfg.scene.robot.init_state.pos[2])
    if args.video:  # 카메라가 한 로봇을 따라간다
        vi = next((k for k, e in enumerate(eps) if e['key'] == args.video_key), 0)
        env_cfg.viewer.origin_type = 'asset_root'
        env_cfg.viewer.asset_name = 'robot'
        env_cfg.viewer.env_index = vi
        env_cfg.viewer.eye = (-2.5, -2.5, 2.0)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.3)
        if args.cam == 'follow':  # FPMO: 매 걸음 직접 카메라 위치를 줌
            env_cfg.viewer.origin_type = 'world'
    spawn_h = args.spawn_h if args.spawn_h is not None else init_z + 0.05

    env = gym.make(args.task, cfg=env_cfg, render_mode='rgb_array' if args.video else None)
    if args.video:
        env = gym.wrappers.RecordVideo(env, video_folder=os.path.splitext(args.out)[0] + '_video',
                                       step_trigger=lambda s: s == 0, video_length=args.video_length, disable_logger=True)
    env = FiniteRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)  # FPMO
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    dev = u.device
    robot = u.scene['robot']
    cmd_term = u.command_manager.get_term('base_velocity')
    dt = u.step_dt
    n_fwd = int(round(FWD / args.fwd_speed / dt))
    n_turn = int(round(TURN / args.turn_speed / dt))
    n_settle = int(round(args.settle_s / dt))

    W = [np.asarray(e['waypoints'], np.float64) for e in eps]
    NW = [e.get('narrow_wp') for e in eps]

    def stair_flags(w):
        # 경유점 i 가 계단 위 = (i-1 -> i) 기울기 > 0.2. 가까운 것(2 칸 안)은 한 구간으로
        f = np.zeros(len(w), bool)
        for i in range(1, len(w)):
            if abs(w[i, 2] - w[i - 1, 2]) / (np.linalg.norm(w[i, :2] - w[i - 1, :2]) + 1e-6) > 0.2:
                f[i] = True
        idx = np.nonzero(f)[0]
        for a_, b_ in zip(idx[:-1], idx[1:]):
            if b_ - a_ <= 2:
                f[a_:b_] = True
        return f

    ON = [stair_flags(w) for w in W]
    if args.stair_mode == 'straight':  # 계단 구간 경유점을 구간 시작(바로 앞 경유점) ~ 끝 직선 위로 옮긴다 (z 는 원래 값)
        for i in range(N):
            f = ON[i]
            k = 1
            while k < len(f):
                if f[k]:
                    j = k
                    while j + 1 < len(f) and f[j + 1]:
                        j += 1
                    a_, b_ = W[i][k - 1, :2].copy(), W[i][j, :2].copy()
                    for m_ in range(k, j):
                        tt = np.dot(W[i][m_, :2] - a_, b_ - a_) / (np.dot(b_ - a_, b_ - a_) + 1e-9)
                        W[i][m_, :2] = a_ + np.clip(tt, 0, 1) * (b_ - a_)
                    k = j + 1
                else:
                    k += 1

    # env origin = 경로 출발점 바닥 -> env 의 reset 이 로봇을 출발점에 세운다 (init z 만큼 위)
    u.scene.terrain.env_origins[:] = torch.tensor([[w[0, 0], w[0, 1], w[0, 2]] for w in W], dtype=torch.float32, device=dev)
    env.reset()

    _jg = torch.Generator(device='cpu').manual_seed(args.seed)

    def jitter_start(pos, yaw):  # 평가 흔들림 측정용: 출발점 · 방향을 조금 흔든다 (경로마다 고정, 시드로 바뀜)
        n = pos.shape[0]
        dxy = (torch.rand(n, 2, generator=_jg) * 2 - 1) * args.start_jitter_m
        dyaw = (torch.rand(n, generator=_jg) * 2 - 1) * math.radians(args.start_jitter_deg)
        pos = pos.clone(); pos[:, :2] += dxy.to(pos.device)
        return pos, yaw + dyaw.to(yaw.device)

    def place_all():
        ids = torch.arange(N, device=dev)
        pos = torch.tensor([[w[0, 0], w[0, 1], w[0, 2] + spawn_h] for w in W], dtype=torch.float32, device=dev)
        yaw = torch.tensor([float(e['start_yaw']) for e in eps], dtype=torch.float32, device=dev)
        if args.start_jitter_m > 0 or args.start_jitter_deg > 0:
            pos, yaw = jitter_start(pos, yaw)
        q = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        robot.write_root_pose_to_sim(torch.cat([pos, q], 1), ids)
        robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), ids)
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel), env_ids=ids)

    arm = fpm_mods.install(env, args)  # FPMO 팔 덮어쓰기
    sc = fpm_mods.StepCounter(env)  # FPMO 디딤 세기
    touch_on_stair = np.zeros(N); touch_all = np.zeros(N)  # FPMO

    def act(o):
        return policy(o)

    obs = env.get_observations()
    place_all()
    cmd_term.vel_command_b[:] = 0.0
    obs = env.get_observations()

    # 상태
    alive = np.ones(N, bool)
    fell = np.zeros(N, bool)
    why = [''] * N
    wi = np.ones(N, int)
    n_act = np.zeros(N, int)
    left = np.zeros(N, int)        # 지금 동작의 남은 step
    kind = np.zeros(N, int)        # 0 멈춤 1 전진 2 왼 3 오
    settle = np.zeros(N, int)
    done_path = np.zeros(N, bool)
    cmd = np.zeros((N, 3), np.float32)
    max_tilt = np.zeros(N)
    min_h = np.full(N, 9.9)
    traj = [[] for _ in range(N)]
    ne_end = np.full(N, np.nan)

    def state():
        pw = robot.data.root_pos_w.cpu().numpy()
        qw = robot.data.root_quat_w.cpu().numpy()  # wxyz
        yaw = np.arctan2(2 * (qw[:, 0] * qw[:, 3] + qw[:, 1] * qw[:, 2]), 1 - 2 * (qw[:, 2] ** 2 + qw[:, 3] ** 2))
        g = robot.data.projected_gravity_b.cpu().numpy()
        tilt = np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1)))
        return pw, yaw, tilt

    scanner = u.scene.sensors.get('height_scanner') if hasattr(u.scene, 'sensors') else None
    ground = {'z': None}

    def update_ground():
        # 발밑 바닥 z = height scan 가운데 광선이 맞은 점 (계단 · 겹치는 층에서도 정확). 못 맞으면 None
        if scanner is None:
            ground['z'] = None
            return
        hz = scanner.data.ray_hits_w[:, scanner.data.ray_hits_w.shape[1] // 2, 2].cpu().numpy()
        ground['z'] = np.where(np.isfinite(hz), hz, np.nan)

    def floor_z(i, p3):
        if ground['z'] is not None and np.isfinite(ground['z'][i]):
            return ground['z'][i]
        w = W[i]  # 대신: 3D 로 가장 가까운 경유점 높이 (2D 면 다른 층 경유점을 고를 수 있다)
        k = int(np.argmin(np.linalg.norm(w - p3, axis=1)))
        return w[k, 2]

    warm = int(round(args.warmup_s / dt))
    total = warm + args.max_actions * (max(n_fwd, n_turn) + n_settle) + 10
    cam = {'yaw': None, 'p': None}  # FPMO

    def cam_update(pw, yaw):  # FPMO: 진행 방향 뒤 · 옆에서 부드럽게 따라가는 카메라
        p, y = pw[vi].astype(float), float(yaw[vi])
        if cam['yaw'] is None:
            cam['yaw'], cam['p'] = y, p.copy()
        cam['yaw'] += 0.03 * ((y - cam['yaw'] + np.pi) % (2 * np.pi) - np.pi)
        cam['p'] += 0.15 * (p - cam['p'])
        a = cam['yaw'] + np.pi + np.radians(args.cam_side_deg)
        c = cam['p']
        eye = (c[0] + args.cam_dist * np.cos(a), c[1] + args.cam_dist * np.sin(a), c[2] + args.cam_h)
        u.sim.set_camera_view(eye=eye, target=(c[0], c[1], c[2] - 0.2))

    for it in range(total):
        pw, yaw, tilt = state()
        if args.video and args.cam == 'follow':  # FPMO
            cam_update(pw, yaw)
        update_ground()
        if it >= warm:
            for i in range(N):
                if not alive[i]:
                    continue
                h = pw[i, 2] - floor_z(i, pw[i])
                max_tilt[i] = max(max_tilt[i], tilt[i])
                min_h[i] = min(min_h[i], h)
                if tilt[i] > args.fall_tilt_deg or h < args.fall_h:
                    fell[i], alive[i], why[i] = True, False, f'fall (tilt {tilt[i]:.0f} · h {h:.2f})'
                    cmd[i] = 0
                    continue
                if args.follow == 'smooth':
                    w = W[i]
                    while wi[i] < len(w) - 1 and np.linalg.norm(w[wi[i], :2] - pw[i, :2]) < 0.4:
                        wi[i] += 1
                    if (wi[i] >= len(w) - 1 and np.linalg.norm(w[-1, :2] - pw[i, :2]) < 0.3) or it >= warm + args.max_actions * 30:
                        alive[i] = False
                        done_path[i] = wi[i] >= len(w) - 1
                        ne_end[i] = float(np.linalg.norm(w[-1, :2] - pw[i, :2]))
                        cmd[i] = 0
                        continue
                    j = wi[i]
                    while j < len(w) - 1 and np.linalg.norm(w[j, :2] - pw[i, :2]) < args.lookahead:
                        j += 1
                    dp = w[j, :2] - pw[i, :2]
                    e_ = (math.atan2(dp[1], dp[0]) - yaw[i] + math.pi) % (2 * math.pi) - math.pi
                    on_st = bool(ON[i][wi[i]] or ON[i][min(wi[i] + 1, len(w) - 1)])
                    if on_st:
                        cmd[i] = [args.v_stair, 0, float(np.clip(1.5 * e_, -args.stair_wz, args.stair_wz))]
                    elif abs(e_) > math.radians(40):
                        cmd[i] = [0, 0, 0.75 * (1 if e_ > 0 else -1)]
                    else:
                        cmd[i] = [args.v_flat, 0, float(np.clip(1.5 * e_, -0.75, 0.75))]
                    if it % 25 == 0:
                        traj[i].append([round(float(x), 3) for x in pw[i]] + [5 if on_st else 6])
                        n_act[i] += 1
                    continue
                if left[i] > 0:  # 동작 진행 중
                    if kind[i] == 4:  # 계단 직진: 경유점 넘기기 · 방향 보정 매 step, 동작 끝나도 멈추지 않음
                        while wi[i] < len(W[i]) and np.linalg.norm(W[i][wi[i], :2] - pw[i, :2]) < FWD * 0.6:
                            wi[i] += 1
                        tgt = min(wi[i] + 1, len(W[i]) - 1)
                        dp = W[i][tgt, :2] - pw[i, :2]
                        e_ = (math.atan2(dp[1], dp[0]) - yaw[i] + math.pi) % (2 * math.pi) - math.pi
                        cmd[i] = [args.fwd_speed, 0, float(np.clip(args.steer_gain * e_, -args.turn_speed, args.turn_speed))]
                        left[i] -= 1
                        continue
                    if kind[i] == 1 and NW[i] is not None and NW[i][min(wi[i], len(NW[i]) - 1)] and args.steer_gain > 0:
                        dp = W[i][wi[i], :2] - pw[i, :2]
                        e_ = (math.atan2(dp[1], dp[0]) - yaw[i] + math.pi) % (2 * math.pi) - math.pi
                        cmd[i] = [args.fwd_speed, 0, float(np.clip(args.steer_gain * e_, -args.turn_speed, args.turn_speed))]
                    left[i] -= 1
                    if left[i] == 0:
                        settle[i] = n_settle
                        cmd[i] = 0
                    continue
                if settle[i] > 0:
                    settle[i] -= 1
                    continue
                # 다음 동작 고르기
                if it % 50 == 0 or True:
                    traj[i].append([round(float(x), 3) for x in pw[i]])
                w = W[i]
                while wi[i] < len(w) and np.linalg.norm(w[wi[i], :2] - pw[i, :2]) < FWD * 0.6:
                    wi[i] += 1
                if wi[i] >= len(w) or n_act[i] >= args.max_actions:
                    alive[i] = False
                    done_path[i] = wi[i] >= len(w)
                    ne_end[i] = float(np.linalg.norm(w[-1, :2] - pw[i, :2]))  # 끝난 순간 (뒤에 서 있으며 밀리는 것 제외)
                    cmd[i] = 0
                    continue
                dp = w[wi[i], :2] - pw[i, :2]
                d = (math.atan2(dp[1], dp[0]) - yaw[i] + math.pi) % (2 * math.pi) - math.pi
                stair_now = args.stair_mode == 'straight' and ON[i][wi[i]]
                stair_next = args.stair_mode == 'straight' and (not ON[i][wi[i]]) and wi[i] + 1 < len(w) and ON[i][wi[i] + 1]
                thr = args.align_deg if stair_next else args.turn_threshold_deg
                if stair_now:  # 계단 위: 회전 · 멈춤 없이 전진 + 걸으면서 방향 보정
                    kind[i] = 4
                    cmd[i] = [args.fwd_speed, 0, 0]
                    left[i] = n_fwd
                    n_act[i] += 1
                    traj[i][-1].append(4)
                    continue
                if abs(d) > math.radians(thr):
                    kind[i] = 2 if d > 0 else 3
                    cmd[i] = [0, 0, args.turn_speed * (1 if d > 0 else -1)]
                    left[i] = n_turn
                else:
                    kind[i] = 1
                    cmd[i] = [args.fwd_speed, 0, 0]
                    left[i] = n_fwd
                n_act[i] += 1
                traj[i][-1].append(int(kind[i]))
        cmd_term.vel_command_b[:] = torch.from_numpy(cmd).to(dev)
        if arm is not None:  # FPMO
            arm.on_step(None)
        prev_touch = sc.touch.cpu().numpy().copy()  # FPMO
        with torch.inference_mode():
            obs, _, dones, _ = env.step(act(obs))
            if hasattr(policy, 'reset'):
                policy.reset(dones)
        sc.update(None)  # FPMO
        dt_touch = sc.touch.cpu().numpy() - prev_touch
        if it >= warm:
            for i in np.nonzero(alive)[0]:
                touch_all[i] += dt_touch[i]
                if ON[i][min(wi[i], len(W[i]) - 1)]:
                    touch_on_stair[i] += dt_touch[i]
        tm = u.termination_manager
        term = tm.terminated.cpu().numpy()
        for i in (np.nonzero(term & alive)[0] if it >= warm else []):
            fell[i], alive[i], why[i] = True, False, 'fall (body contact)'
        if it % 500 == 0:
            print(f'[noeun] step {it}/{total} alive {alive.sum()} fell {fell.sum()} done {done_path.sum()}', flush=True)
        if not alive.any() and it > warm:
            break

    pw, yaw, tilt = state()
    rows = []
    for i, e in enumerate(eps):
        ne = float(ne_end[i])  # 경로를 끝낸 순간의 목표 거리 (넘어졌거나 동작 한도면 nan)
        ok = bool((not fell[i]) and done_path[i] and ne < 0.5)
        dzp = float(W[i][:, 2].max() - W[i][:, 2].min())
        rows.append(dict(key=e['key'], success=ok, fell=bool(fell[i]), why=why[i] or ('success' if ok else 'not_reached'),
                         ne=ne, n_actions=int(n_act[i]), path_dz=dzp, max_tilt=float(max_tilt[i]), min_h=float(min_h[i]),
                         traj=traj[i], touch_on_stair=float(touch_on_stair[i]), touch_all=float(touch_all[i])))  # FPMO
    res = dict(tag=args.tag, arm_mode=args.arm_mode, payload=args.payload, task=args.task,  # FPMO
                checkpoint=args.checkpoint, args=vars(args), n=N,
               success=sum(r['success'] for r in rows), fell=sum(r['fell'] for r in rows), results=rows)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump(res, open(args.out, 'w'))
    print(f'NOEUN_DONE n {N} success {res["success"]} fell {res["fell"]}', flush=True)
    env.close()


if __name__ == '__main__':
    main()
    app.close()
