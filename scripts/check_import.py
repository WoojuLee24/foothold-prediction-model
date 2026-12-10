"""import 확인 (GPU 없이): rsl_rl 버전 · fpm 패키지 · 작업 등록."""
import importlib.metadata as md, sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import rsl_rl, gymnasium as gym
print("rsl_rl", md.version("rsl-rl-lib"), rsl_rl.__file__, flush=True)
import fpm  # noqa
print("fpm", fpm.__file__, flush=True)
print([k for k in gym.registry if k.startswith("FPM")], flush=True)
print("isaaclab", md.version("isaaclab"), flush=True)
app.close()
