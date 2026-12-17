"""
utils/schedule.py — learning-rate and loss-weight schedules (all pure functions of the step).

WSD (Warmup -> Stable -> Decay):
    step < warmup               : lr * (step + 1) / warmup
    warmup <= step < decay_start: lr
    decay phase                 : lr * (min + (1 - min) * f(p)),  p in [0, 1] over the last `decay_frac`
                                  f = 1 - sqrt(p) ("1-sqrt", Hagele et al. 2024) | 1 - p | cosine
Because the multiplier depends only on the step, resuming mid-plateau is exact, and a run can be
extended (larger total_steps) without disturbing the stable phase that already happened.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch


def wsd_multiplier(step: int, total_steps: int, warmup_steps: int, decay_frac: float,
                   min_ratio: float, shape: str = "1-sqrt") -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_start = int(total_steps * (1.0 - decay_frac))
    if decay_frac <= 0 or step < decay_start:
        return 1.0
    p = min(1.0, (step - decay_start) / max(1, total_steps - decay_start))
    if shape == "1-sqrt":
        f = 1.0 - math.sqrt(p)
    elif shape == "linear":
        f = 1.0 - p
    elif shape == "cosine":
        f = 0.5 * (1.0 + math.cos(math.pi * p))
    else:
        raise ValueError(shape)
    return min_ratio + (1.0 - min_ratio) * f


class WSDScheduler:
    """Sets group['lr'] = group['initial_lr'] * multiplier(step). state_dict holds only the step."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int,
                 decay_frac: float, min_ratio: float, shape: str = "1-sqrt"):
        self.opt = optimizer
        self.total, self.warmup, self.decay_frac = total_steps, warmup_steps, decay_frac
        self.min_ratio, self.shape = min_ratio, shape
        for g in optimizer.param_groups:
            g.setdefault("initial_lr", g["lr"])
        self.step_num = 0
        self._apply()

    def multiplier(self, step: int = None) -> float:
        return wsd_multiplier(self.step_num if step is None else step, self.total, self.warmup,
                              self.decay_frac, self.min_ratio, self.shape)

    def _apply(self) -> None:
        m = self.multiplier()
        for g in self.opt.param_groups:
            g["lr"] = g["initial_lr"] * m

    def step(self) -> None:
        self.step_num += 1
        self._apply()

    def get_last_lr(self) -> List[float]:
        return [g["lr"] for g in self.opt.param_groups]

    def state_dict(self) -> Dict:
        return {"step_num": self.step_num}

    def load_state_dict(self, sd: Dict) -> None:
        self.step_num = int(sd["step_num"])
        self._apply()


def mtp_lambda(step: int, total_steps: int, start: float, end: float, switch_frac: float) -> float:
    """DeepSeek-V3: lambda = 0.3 for the first ~68% of training, then 0.1."""
    return start if step < int(total_steps * switch_frac) else end
