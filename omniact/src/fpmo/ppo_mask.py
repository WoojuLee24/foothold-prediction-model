"""PPO 팔 칸 가리기 (fpm03 v3, 12-10).

팔 14 를 바깥에서 덮어쓰면 정책의 팔 출력은 몸에 아무 영향이 없음. 그런데 PPO 는 29 칸 전부의
log 확률 · 엔트로피로 학습하므로, 팔 칸은 엔트로피 보너스만 받아 잡음이 끝없이 커지고, 그 잡음이
중요도 비율 (ratio) · KL 학습률 조절을 흔들어 다리 학습까지 무너뜨림 (03x · v2 에서 확인).
→ 정책 분포에서 팔 칸을 뺌: log 확률 · 엔트로피 = 팔 아닌 15 칸 합, 뽑은 행동의 팔 칸 = 평균 (잡음 없음),
  KL 계산용 평균 · 표준편차의 팔 칸 = 고정값 (KL 0). 신경망 모양 · 가중치 파일은 그대로 (29 출력).
"""
from __future__ import annotations

import torch
from rsl_rl.modules import actor_critic as _ac

from .lowbody import ARM_JOINTS, POLICY_JOINTS

ARM_IDX = [POLICY_JOINTS.index(n) for n in ARM_JOINTS]
_applied = False


def apply():
    global _applied
    if _applied:
        return
    _applied = True
    AC = _ac.ActorCritic
    mask_cache = {}

    def _mask(t):
        k = (t.shape[-1], t.device)
        if k not in mask_cache:
            with torch.inference_mode(False):  # 수집 (inference) 중 처음 만들어도 학습 때 쓸 수 있게
                m = torch.ones(t.shape[-1], device=t.device)
                m[ARM_IDX] = 0.0
            mask_cache[k] = m
        return mask_cache[k]

    orig_act = AC.act

    def act(self, obs, **kw):
        a = orig_act(self, obs, **kw)
        m = _mask(a)
        return a * m + self.distribution.mean * (1 - m)

    def get_actions_log_prob(self, actions):
        lp = self.distribution.log_prob(actions)
        return (lp * _mask(lp)).sum(dim=-1)

    def entropy(self):
        e = self.distribution.entropy()
        return (e * _mask(e)).sum(dim=-1)

    def action_mean(self):
        mu = self.distribution.mean
        m = _mask(mu)
        return mu * m  # 팔 칸 0 → KL 의 평균 차 항 0

    def action_std(self):
        s = self.distribution.stddev
        m = _mask(s)
        return s * m + (1 - m)  # 팔 칸 1 → KL 의 표준편차 항 0

    AC.act = act
    AC.get_actions_log_prob = get_actions_log_prob
    AC.entropy = property(entropy)
    AC.action_mean = property(action_mean)
    AC.action_std = property(action_std)
    print(f"[fpmo] PPO 팔 칸 가리기 적용 (칸 {ARM_IDX})")
