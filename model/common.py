"""
model/common.py — building blocks shared by MLA, MoE, MTP and the full model.

* RMSNorm               : always computes in fp32 (x^2 overflows fp16 once |x| > ~256)
* RotaryEmbedding       : cos/sin computed on the fly from explicit position_ids (fp32),
                          so left-padded batches and arbitrary offsets work with no cache table
* apply_rotary          : "rotate-half" RoPE, applied in fp32 and cast back
* SwiGLU                : gated FFN used by the dense layer, shared experts and routed experts
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(in_dtype)


class RotaryEmbedding(nn.Module):
    """
    Produces (cos, sin) of shape [B, T, dim] for given integer position_ids [B, T].

    inv_freq is deliberately NOT a buffer: `model.to(torch.float16)` (e.g. for the frozen GRPO
    reference model) would silently round it to fp16 and corrupt rotary angles at large positions.
    It is recomputed in fp32 on each call (dim/2 elements, negligible cost).
    """

    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0
        self.dim, self.theta = dim, theta

    def inv_freq(self, device) -> torch.Tensor:
        return 1.0 / (self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim))

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor):
        # position_ids: [B, T] (long). Computed in fp32 regardless of autocast or module dtype.
        with torch.autocast(device_type=position_ids.device.type, enabled=False):
            freqs = position_ids.float()[..., None] * self.inv_freq(position_ids.device)   # [B, T, dim/2]
            emb = torch.cat((freqs, freqs), dim=-1)                          # [B, T, dim]
            return emb.cos(), emb.sin()


class SwiGLU(nn.Module):
    """
    FFN(x) = W_down( SiLU(W_gate x) * W_up x ), with W_gate and W_up fused into one matmul
    (`w_gate_up`, output = [gate | up]). Used for the dense layer and the shared experts.
    """

    def __init__(self, d_model: int, inter: int, init_std: float = 0.02, out_std: Optional[float] = None):
        super().__init__()
        self.inter = inter
        self.w_gate_up = nn.Linear(d_model, 2 * inter, bias=False)
        self.w_down = nn.Linear(inter, d_model, bias=False)
        nn.init.normal_(self.w_gate_up.weight, std=init_std)
        nn.init.normal_(self.w_down.weight, std=out_std if out_std is not None else init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


def autocast_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype matmuls will run in for tensors on x's device (autocast dtype if enabled, else x.dtype)."""
    dev = x.device.type
    try:
        if torch.is_autocast_enabled(dev):
            return torch.get_autocast_dtype(dev)
    except TypeError:                                   # older torch: no device arg
        if dev == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
    return x.dtype


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x   : [..., T, dim]  (e.g. [B, H, T, dim] or [B, T, dim])
    cos : broadcastable to x (caller unsqueezes the head axis when needed)
    Rotation is done in fp32 and cast back to x.dtype.
    """
    xf = x.float()
    out = xf * cos + _rotate_half(xf) * sin
    return out.to(x.dtype)
