"""
utils/optim.py — optimizer factory: AdamW (default) or hybrid Muon + AdamW (--optimizer muon).

Muon (Jordan et al. 2024; "Muon is Scalable", Moonshot/Moonlight 2025)
---------------------------------------------------------------------
For hidden weight matrices only (attention projections, dense/shared FFN, stacked routed experts
[E, a, b] treated as E separate matrices):
    m   <- mu * m + g                              (momentum, Nesterov look-ahead g + mu * m)
    O   <- NewtonSchulz5(nesterov update)          (approximate orthogonalisation U V^T)
    W   <- W * (1 - lr * wd) - lr * 0.2 * sqrt(max(a, b)) * O
The 0.2 * sqrt(max dim) factor matches AdamW's update RMS (Moonlight), so the AdamW learning rate and
weight decay can be reused unchanged. Embeddings (tied output head), norms and router centroids keep AdamW.
Newton-Schulz runs in FP32 (T4 has no bf16; the matrices are small).

Both kinds of parameter live in ONE torch.optim.Optimizer, so torch.amp.GradScaler.step() and
checkpointing work exactly as with AdamW.
"""

from __future__ import annotations

import math
from typing import List

import torch


def build_optimizer(model, tcfg, device: torch.device) -> torch.optim.Optimizer:
    groups = model.param_groups(tcfg.weight_decay)
    betas = tuple(tcfg.betas)
    if tcfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=tcfg.lr, betas=betas, eps=tcfg.adam_eps,
                                 fused=(device.type == "cuda"))
    if tcfg.optimizer == "muon":
        decay, no_decay = groups
        muon_params = [p for p in decay["params"] if p.ndim >= 2]
        adam_decay = [p for p in decay["params"] if p.ndim < 2]
        return MuonAdamW([
            {"params": muon_params, "use_muon": True, "weight_decay": tcfg.weight_decay},
            {"params": adam_decay, "use_muon": False, "weight_decay": tcfg.weight_decay},
            {"params": no_decay["params"], "use_muon": False, "weight_decay": 0.0},
        ], lr=tcfg.lr, betas=betas, eps=tcfg.adam_eps)
    raise ValueError(f"unknown optimizer '{tcfg.optimizer}'")


@torch.no_grad()
def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched quintic Newton-Schulz iteration -> approximately orthogonal matrix with G's shape."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, betas=betas,
                        eps=eps, weight_decay=weight_decay, use_muon=False)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if group["use_muon"]:
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(group["momentum"]).add_(g)
                    upd = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                    O = newton_schulz5(upd, group["ns_steps"])
                    scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
                    p.mul_(1.0 - lr * wd)
                    p.add_(O.to(p.dtype), alpha=-lr * scale)
                else:
                    b1, b2 = group["betas"]
                    if "step" not in st:
                        st["step"] = torch.zeros((), dtype=torch.float32)
                        st["exp_avg"] = torch.zeros_like(g)
                        st["exp_avg_sq"] = torch.zeros_like(g)
                    st["step"] += 1
                    t = st["step"].item()
                    st["exp_avg"].mul_(b1).add_(g, alpha=1 - b1)
                    st["exp_avg_sq"].mul_(b2).addcmul_(g, g, value=1 - b2)
                    denom = (st["exp_avg_sq"] / (1 - b2 ** t)).sqrt_().add_(group["eps"])
                    p.mul_(1.0 - lr * wd)
                    p.addcdiv_((st["exp_avg"] / (1 - b1 ** t)).to(p.dtype), denom.to(p.dtype), value=-lr)
        return loss


def param_count_by_kind(opt: torch.optim.Optimizer) -> List[str]:
    out = []
    for i, g in enumerate(opt.param_groups):
        n = sum(p.numel() for p in g["params"])
        kind = "muon" if g.get("use_muon") else "adamw"
        out.append(f"group{i}:{kind}:{n / 1e6:.2f}M wd={g['weight_decay']}")
    return out
