"""
rl/grpo.py — the GRPO math (critic-free), with Dr. GRPO and DAPO modifications. Pure tensor functions.

Advantages (per group of G completions of one prompt)
    A_i = r_i - mean_G(r)                         Dr. GRPO default (std_normalize=False): no difficulty bias
    A_i = (r_i - mean_G(r)) / (std_G(r) + 1e-8)   original GRPO (std_normalize=True), kept for ablation

Per-token objective (to MINIMISE), token t of completion i:
    rho   = exp(clamp(logp_theta - logp_old, -20, 20))
    pg    = -min(rho * A_i, clip(rho, 1 - eps_low, 1 + eps_high) * A_i)        DAPO clip-higher (0.2 / 0.28)
    kl    = exp(d) - d - 1,  d = clamp(logp_ref - logp_theta, -20, 20)           k3 estimator (>= 0, unbiased)
    loss  = pg + beta * kl                                                     (beta = 0 by default)

Aggregation
    "token"   : sum over every completion token in the GLOBAL batch / number of those tokens  (DAPO, Dr. GRPO)
    "seq_mean": mean over sequences of (mean over that sequence's tokens)                    (original GRPO)
The normaliser is all-reduced across ranks and each rank's loss is multiplied by world_size, so after DDP
averages gradients the result is exactly the global token mean regardless of how tokens split across GPUs.

Dynamic sampling (DAPO): groups whose G rewards are all equal have zero advantage -> no signal; they are
dropped and replaced by fresh rollouts (train_grpo.py).
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import torch


def group_advantages(rewards: torch.Tensor, group_size: int, std_normalize: bool = False,
                     eps: float = 1e-8) -> torch.Tensor:
    r = rewards.view(-1, group_size).float()
    adv = r - r.mean(dim=1, keepdim=True)
    if std_normalize:
        adv = adv / (r.std(dim=1, unbiased=False, keepdim=True) + eps)
    return adv.view(-1)


def zero_variance_groups(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    r = rewards.view(-1, group_size)
    return (r.max(dim=1).values - r.min(dim=1).values) == 0


def grpo_token_loss(new_lp: torch.Tensor, old_lp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor,
                    eps_low: float = 0.2, eps_high: float = 0.28, ref_lp: Optional[torch.Tensor] = None,
                    beta: float = 0.0, clamp: float = 20.0) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """new_lp/old_lp/ref_lp/mask: [B, T]; adv: [B]. Returns (per-token loss [B, T], detached stats)."""
    m = mask.float()
    log_ratio = (new_lp - old_lp).clamp(-clamp, clamp)
    ratio = torch.exp(log_ratio)
    A = adv.unsqueeze(1).to(ratio.dtype)
    surr1 = ratio * A
    surr2 = ratio.clamp(1.0 - eps_low, 1.0 + eps_high) * A
    loss = -torch.minimum(surr1, surr2)
    kl = torch.zeros_like(loss)
    if beta > 0 and ref_lp is not None:
        d = (ref_lp - new_lp).clamp(-clamp, clamp)
        kl = torch.exp(d) - d - 1.0
        loss = loss + beta * kl
    n = m.sum().clamp_min(1.0)
    with torch.no_grad():
        stats = {
            "clip_frac": ((surr2 < surr1).float() * m).sum() / n,
            "ratio_mean": (ratio * m).sum() / n,
            "kl": (kl * m).sum() / n,
            "approx_kl_old": ((ratio - 1 - log_ratio) * m).sum() / n,
        }
    return loss * m, stats


def aggregate(loss_tok: torch.Tensor, mask: torch.Tensor, mode: str, global_norm: float, world_size: int) -> torch.Tensor:
    """global_norm = all-reduced #tokens ("token") or #sequences ("seq_mean") of the whole rollout batch."""
    if mode == "token":
        local = loss_tok.sum()
    elif mode == "seq_mean":
        local = (loss_tok.sum(dim=1) / mask.float().sum(dim=1).clamp_min(1.0)).sum()
    else:
        raise ValueError(mode)
    return local * world_size / max(global_norm, 1.0)


class Curriculum:
    """
    Chooses (task, difficulty) per prompt. With curriculum on, difficulty d is sampled with weight
    p_d (1 - p_d) + 0.02 where p_d is an EMA of the solve rate: levels the model solves about half the time
    give the most reward variance (hence GRPO signal); solved or hopeless levels are rarely drawn.
    State is updated from statistics all-reduced over ranks, so every rank holds the same curriculum.
    """

    def __init__(self, task_mix: str, enabled: bool = True, ema: float = 0.8, levels=(1, 2, 3, 4, 5)):
        self.mix = {k: float(v) for k, v in (kv.split(":") for kv in task_mix.split(","))}
        self.kinds = list(self.mix)
        self.levels = list(levels)
        self.enabled, self.ema = enabled, ema
        self.p = {(k, d): 0.5 for k in self.kinds for d in self.levels}

    def sample(self, rng: random.Random) -> Tuple[str, int]:
        kind = rng.choices(self.kinds, weights=[self.mix[k] for k in self.kinds])[0]
        if not self.enabled:
            return kind, rng.choice(self.levels)
        w = [self.p[(kind, d)] * (1 - self.p[(kind, d)]) + 0.02 for d in self.levels]
        return kind, rng.choices(self.levels, weights=w)[0]

    def stats_tensor(self, results: List[Tuple[str, int, float]], device) -> torch.Tensor:
        """results: (kind, difficulty, solve_rate_of_group) -> [K, L, 2] sums (solve, count)."""
        t = torch.zeros(len(self.kinds), len(self.levels), 2, dtype=torch.float64, device=device)
        for kind, d, rate in results:
            t[self.kinds.index(kind), self.levels.index(d)] += torch.tensor([rate, 1.0], dtype=torch.float64, device=device)
        return t

    def update(self, t: torch.Tensor) -> None:
        for i, k in enumerate(self.kinds):
            for j, d in enumerate(self.levels):
                s, n = t[i, j].tolist()
                if n > 0:
                    self.p[(k, d)] = self.ema * self.p[(k, d)] + (1 - self.ema) * (s / n)

    def summary(self) -> Dict[str, float]:
        return {f"curriculum/{k}_d{d}": v for (k, d), v in self.p.items()}

    def state_dict(self) -> Dict:
        return {f"{k}|{d}": v for (k, d), v in self.p.items()}

    def load_state_dict(self, sd: Dict) -> None:
        for key, v in sd.items():
            k, d = key.split("|")
            if (k, int(d)) in self.p:
                self.p[(k, int(d))] = float(v)


def rollout_generator_seed(seed: int, step: int, rank: int, rnd: int) -> int:
    return (seed * 1_000_003 + step * 1009 + rank * 101 + rnd * 7) % (2 ** 63 - 1)
