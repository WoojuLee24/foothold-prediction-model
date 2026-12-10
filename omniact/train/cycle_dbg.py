import argparse
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import fpmo  # noqa
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
cfg = parse_env_cfg("FPMO-G1Dex3-Play-v0", device="cuda:0", num_envs=2)
def walk(o, path, stack):
    if id(o) in stack:
        print("[CYC]", path, flush=True); return True
    if hasattr(o, "__dataclass_fields__"):
        stack = stack | {id(o)}
        for k in o.__dataclass_fields__:
            if walk(getattr(o, k), path + "." + k, stack): return True
    elif isinstance(o, dict):
        for k, v in o.items():
            if walk(v, path + f"[{k}]", stack | {id(o)}): return True
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            if walk(v, path + f"[{i}]", stack | {id(o)}): return True
    return False
import sys, traceback
try:
    cfg.validate()
except RecursionError as e:
    tb = e.__traceback__; fr = []
    while tb: fr.append(tb.tb_frame); tb = tb.tb_next
    for f in fr[:40]:
        if "prefix" in f.f_locals: print("[PFX]", f.f_locals.get("prefix"), type(f.f_locals.get("obj")).__name__, flush=True)

app.close()
