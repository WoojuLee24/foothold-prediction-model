"""노은역 + Isaac 계단 시험장 표준 평가 결과 → 마크다운 표 (g1_walk_rl tools/std_summary.py 와 같은 묶음, FPM 판).
  python3 scripts/summ_std.py <results 폴더> <tag> [<tag> ...]
노은역: 계단 52 × 0.5 · 0.3 흔들기 5 (평균, 범위) · 전체 192 에서 평지 140 / 계단 52 · 물건 3 종 (0.5 계단).
Isaac: 27 실행 + 마찰 0.4 계단 2 → 통과 / 못 감 / 넘어짐 %, 전체 통과 %.
걸음: Isaac 계단 단 0.16 · 폭 0.33 (cont) 속도별 오름 / 내림 한 칸당 걸음.
"""
import collections as C
import json
import os
import statistics as st
import sys

R, tags = sys.argv[1], sys.argv[2:]


def jl(p):
    p = os.path.join(R, p)
    return json.load(open(p)) if os.path.exists(p) else None


def rng(x):
    return f"{st.mean(x):.1f} ({min(x)}~{max(x)})" if x else "–"


print("### 노은역 (계단 52 · 평지 140, 마찰 0.5)\n")
print("| 모델 | 0.5 계단 성공 (흔들기 5) | 0.5 계단 넘어짐 | 0.3 계단 성공 | 0.3 계단 넘어짐 | 0.5+0.3 계단 평균 | 평지 0.5 성공/넘어짐 | 평지 0.3 | 물건 0.4R 성공/넘어짐 | 물건 1.0R | 물건 0.5+0.5 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for t in tags:
    row, avg = [t], []
    for v in ("0.5", "0.3"):
        s, f = [], []
        for j in range(1, 6):
            d = jl(f"std_{t}_nv_stair_v{v}_j{j}.json")
            if d:
                s.append(d["success"]); f.append(d["fell"])
        row += [rng(s) + (f" [{len(s)}/5]" if 0 < len(s) < 5 else ""), rng(f)]
        if s:
            avg.append(st.mean(s))
    row.append(f"{st.mean(avg):.1f}" if len(avg) == 2 else "–")
    for v in ("0.5", "0.3"):
        d = jl(f"std_{t}_nv_all_v{v}.json")
        if d:
            fl = [r for r in d["results"] if "multifloor" not in r["key"]]
            row.append(f"{sum(r['success'] for r in fl)}/{sum(r['fell'] for r in fl)} (of {len(fl)})")
        else:
            row.append("–")
    for pl in ("0.4R", "1.0R", "0.5LR"):
        d = jl(f"std_{t}_nv_hold{pl}_stair_v0.5.json")
        row.append(f"{d['success']}/{d['fell']}" if d else "–")
    print("| " + " | ".join(row) + " |")

print("\n### Isaac 계단 시험장 (통과 / 못 감 / 넘어짐 %, 단 0.10 · 0.16 · 0.20 + 평지)\n")
cells = [(m, v) for m in ("cont", "stopgo", "stopgo_turn") for v in ("0.3", "0.5", "0.8")]
print("| 모델 | " + " | ".join(f"{m} {v}" for m, v in cells) + " | 마찰 0.4 cont | 마찰 0.4 stopgo_turn | **전체 통과 %** |")
print("|---|" + "---|" * (len(cells) + 3))
for t in tags:
    row, tot = [t], [0.0, 0]
    for m, v in cells:
        a = [0, 0, 0, 0]
        for w in ("0.25", "0.33", "0.40"):
            d = jl(f"std_{t}_ev_{m}_v{v}_w{w}.json")
            if d:
                for r in d["rows"]:
                    a[0] += r["pass_rate"] * r["n"]; a[1] += r["fall_rate"] * r["n"]; a[2] += r["n"]
                tot[0] += sum(r["pass_rate"] for r in d["rows"]) / len(d["rows"]); tot[1] += 1
        row.append(f"{100*a[0]/a[2]:.1f} / {100*(a[2]-a[0]-a[1])/a[2]:.1f} / {100*a[1]/a[2]:.1f}" if a[2] else "–")
    for m in ("cont", "stopgo_turn"):
        d = jl(f"std_{t}_evf_f0.4_{m}.json")
        if d:
            n = sum(r["n"] for r in d["rows"]); p = sum(r["pass_rate"] * r["n"] for r in d["rows"]); f = sum(r["fall_rate"] * r["n"] for r in d["rows"])
            row.append(f"{100*p/n:.1f} / {100*(n-p-f)/n:.1f} / {100*f/n:.1f}")
            tot[0] += sum(r["pass_rate"] for r in d["rows"]) / len(d["rows"]); tot[1] += 1
        else:
            row.append("–")
    row.append(f"**{100*tot[0]/tot[1]:.1f}** ({tot[1]} 실행)" if tot[1] else "–")
    print("| " + " | ".join(row) + " |")

print("\n### 계단 한 칸당 걸음 (Isaac 계단 단 0.16 · 폭 0.33, cont, 넘어지지 않은 로봇, 디딤 = 발이 0.08 s 이상 떴다 닿음)\n")
print("| 모델 | 0.3 오름 / 내림 | 0.5 오름 / 내림 | 0.8 오름 / 내림 |")
print("|---|---|---|---|")
for t in tags:
    row = [t]
    for v in ("0.3", "0.5", "0.8"):
        d = jl(f"std_{t}_gait_v{v}.json") or jl(f"std_{t}_ev_cont_v{v}_w0.33.json")
        if d:
            r = {x["terrain"]: x for x in d["rows"]}
            up, dn = r.get("up_0.16", {}).get("steps_per_stair"), r.get("down_0.16", {}).get("steps_per_stair")
            row.append(f"{up:.2f} / {dn:.2f}" if up is not None and dn is not None else "–")
        else:
            row.append("–")
    print("| " + " | ".join(row) + " |")
