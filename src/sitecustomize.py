"""fpm_omniact 호환 shim (컨테이너 PYTHONPATH 의 /ws/code/src 에 있어 python 시작 때 자동 로드).

Isaac Lab 2.3.2 의 RslRlPpoAlgorithmCfg 에는 2.3.0 에 없던 `optimizer` 필드 (기본 "adam") 가 있어
to_dict() 결과가 rsl-rl-lib 3.3.0 (upstream 요구 버전) 의 PPO.__init__ 에 그대로 넘어가 TypeError 가 난다.
rsl-rl 3.3.0 PPO 는 항상 Adam 을 쓰므로 optimizer == "adam" 이면 빼고 넘긴다 (다른 값이면 그대로 둬서 오류가 나게).
upstream 코드 · 설치 패키지는 고치지 않는다 — rsl_rl.algorithms.ppo 가 import 된 직후 PPO.__init__ 만 감싼다.
"""
import importlib.abc
import importlib.machinery
import sys

_TARGET = "rsl_rl.algorithms.ppo"
_SAFE_DEFAULTS = {"optimizer": ("adam",), "share_cnn_encoders": (False, None)}


def _patch(mod):
    PPO = getattr(mod, "PPO", None)
    if PPO is None or getattr(PPO, "_fpmo_patched", False):
        return
    orig = PPO.__init__

    import inspect
    allowed = set(inspect.signature(orig).parameters)

    def __init__(self, *args, **kwargs):
        # Isaac Lab 2.3.2 에서 새로 생긴 필드 (rsl-rl 3.3.0 이 모름). 기본값일 때만 버림 → 동작 같음. 기본값 아니면 오류.
        for k in [k for k in kwargs if k not in allowed]:
            v = kwargs[k]
            if v in _SAFE_DEFAULTS.get(k, ()):
                kwargs.pop(k)
                print(f"[fpmo-compat] PPO: drop {k}={v!r} (rsl-rl 3.3.0 에 없음, 기본값)", flush=True)
            else:
                raise TypeError(f"[fpmo-compat] PPO 인자 {k}={v!r} 는 rsl-rl 3.3.0 에 없고 기본값도 아님")
        orig(self, *args, **kwargs)

    PPO.__init__ = __init__
    PPO._fpmo_patched = True


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


sys.meta_path.insert(0, _Finder())
