"""repo 평가 (val_loco · val_corr) JSON → 마크다운 표.  python3 scripts/summ_repo.py <results 폴더>"""
import glob, json, os, sys
d = sys.argv[1]
order = ["orig", "armfix", "armrand", "armrand_f0.25", "hold0.4R", "hold1.0R", "hold0.5LR", "orig_v0.3", "armfix_v0.3", "orig_v0.5", "armfix_v0.5"]
print("### 이동 시험 (validate_locomotion, 지형 13 × 약 1,500 에피소드, 10 s)\n")
print("| 조건 | 학습 지형 성공 / 넘어짐 % | 분포 밖 성공 / 넘어짐 % | 계단 내림 성공 / 넘어짐 | 계단 오름 성공 / 넘어짐 | 평지 | 디딤/m 계단 (내림 · 오름) |")
print("|---|---|---|---|---|---|---|")
for n in order:
    f = os.path.join(d, f"fpm01_loco_{n}.json")
    if not os.path.exists(f):
        continue
    r = json.load(open(f)); g = r["groups"]; t = r["terrains"]
    ps, pi_ = t["pyramid_stairs"], t["pyramid_stairs_inv"]
    print(f"| {n} | {g['train (incl. flat)']['success']:.1f} / {g['train (incl. flat)']['falls']:.1f} | {g['ood']['success']:.1f} / {g['ood']['falls']:.1f} | "
          f"{ps['success']:.1f} / {ps['falls']:.1f} | {pi_['success']:.1f} / {pi_['falls']:.1f} | {t['flat']['success']:.1f} / {t['flat']['falls']:.1f} | "
          f"{ps['touch_per_m']:.2f} · {pi_['touch_per_m']:.2f} |")
print("\n### 좁은 길 시험 (validate_corridor, 39 변형 × 192, 4 m)\n")
print("| 조건 | 전체 도착 / 넘어짐 % | 징검 계열 | 계단 계열 | 연속 | straight_stairs (내림?) 도착 | straight_stairs_inv 도착 |")
print("|---|---|---|---|---|---|---|")
for n in order:
    f = os.path.join(d, f"fpm01_corr_{n}.json")
    if not os.path.exists(f):
        continue
    r = json.load(open(f)); s = r["summary"]; v = r["variants"]
    fm = lambda x: f"{x['reached']:.1f} / {x['fell']:.1f}"
    print(f"| {n} | {fm(s['all'])} | {fm(s['sparse'])} | {fm(s['stepped'])} | {fm(s['continuous'])} | {v['straight_stairs']['reached']:.1f} | {v['straight_stairs_inv']['reached']:.1f} |")
