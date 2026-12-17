"""
model/loss.py — language-model losses over a large vocabulary without materialising full logits.

Both implementations return  mean_{labels != -100} CE( cap * tanh( (h W^T) / cap ), labels ),
computed in FP32, in token chunks of `chunk_tokens`.

* "chunked": each chunk runs under non-reentrant activation checkpointing; backward re-computes the
             chunk's logits (one extra [chunk x V x d] matmul per chunk).
* "fused"  : `FusedLinearCrossEntropy` computes the loss AND dL/dh, dL/dW chunk by chunk inside the
             forward pass (softmax - onehot, times the soft-cap derivative), stores only those two
             gradients ([N, d] and [V, d], FP32), and backward just rescales them. No logits are kept
             and nothing is recomputed.

FP16 safety of the fused gradients
----------------------------------
The two gradient matmuls (G @ W and G^T @ h) run in the autocast dtype. Under FP16 their outputs could
overflow (G^T @ h sums over up to `chunk_tokens` rows) or underflow (tiny softmax probabilities).
Before each matmul the FP32 operand is multiplied by a power of two M chosen so that both the scaled
operand and the result's provable upper bound  sum|G| * max|other|  stay <= 2^14, then the FP32
result is divided by M.
Powers of two make the scaling exact, and the gradients are computed UNSCALED (GradScaler's factor
is applied afterwards, in FP32, by backward), so a large loss scale can never overflow these matmuls.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.common import autocast_compute_dtype

IGNORE_INDEX = -100


def softcap_logits(logits: torch.Tensor, cap: float) -> torch.Tensor:
    if cap and cap > 0:
        return cap * torch.tanh(logits / cap)
    return logits


# =============================================================================
# Chunked + checkpointed (reference implementation)
# =============================================================================
def _ce_chunk(h: torch.Tensor, w: torch.Tensor, labels: torch.Tensor, cap: float) -> torch.Tensor:
    logits = softcap_logits(F.linear(h, w).float(), cap)
    return F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX, reduction="sum")


def chunked_lm_loss(h: torch.Tensor, w: torch.Tensor, labels: torch.Tensor, cap: float,
                    chunk_tokens: int = 4096) -> torch.Tensor:
    d = h.shape[-1]
    h, labels = h.reshape(-1, d), labels.reshape(-1)
    n_valid = (labels != IGNORE_INDEX).sum()
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk_tokens):
        hc, lc = h[i:i + chunk_tokens], labels[i:i + chunk_tokens]
        if torch.is_grad_enabled():
            total = total + checkpoint(_ce_chunk, hc, w, lc, cap, use_reentrant=False)
        else:
            total = total + _ce_chunk(hc, w, lc, cap)
    return total / n_valid.clamp_min(1)


# =============================================================================
# Fused linear + cross-entropy
# =============================================================================
_TARGET = 2.0 ** 14            # aim matmul outputs at <= 16384 (FP16 max is 65504)


def _safe_mm(a32: torch.Tensor, b_c: torch.Tensor, b_absmax: torch.Tensor,
             row_abs_sum_max: torch.Tensor, cdt: torch.dtype) -> torch.Tensor:
    """
    FP32 result of a32 @ b computed with operands in `cdt` (b_c is b already cast to cdt).
    For FP16, a32 is pre-multiplied by a power of two m chosen so that BOTH the scaled operand and
    the result are guaranteed <= 2^14:
        |a32 * m| <= rowsum * m            (every entry is bounded by its row's abs-sum)
        |result|  <= rowsum * max|b| * m
    i.e. m <= 2^14 / (rowsum * max(max|b|, 1)). The FP32 result is divided by m (exact).
    """
    if cdt != torch.float16:
        return torch.matmul(a32.to(cdt), b_c).float()
    bound = (row_abs_sum_max * b_absmax.clamp_min(1.0)).clamp_min(1e-30)
    m = torch.exp2(torch.floor(torch.log2(_TARGET / bound))).clamp(2.0 ** -24, 2.0 ** 24)
    return torch.matmul((a32 * m).to(cdt), b_c).float() / m


class FusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, labels, cap: float, chunk_tokens: int):
        # h [N, d], w [V, d], labels [N]
        N = h.shape[0]
        cdt = autocast_compute_dtype(h)
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        valid_all = labels != IGNORE_INDEX
        n_valid = valid_all.sum().clamp_min(1)
        loss_sum = torch.zeros((), dtype=torch.float32, device=h.device)
        grad_h = torch.zeros(h.shape, dtype=torch.float32, device=h.device) if need_h else None
        grad_w = torch.zeros(w.shape, dtype=torch.float32, device=w.device) if need_w else None
        w_c = w.detach().to(cdt)
        w_absmax = w_c.abs().max().float()

        for i in range(0, N, chunk_tokens):
            hc, lc = h[i:i + chunk_tokens].detach().to(cdt), labels[i:i + chunk_tokens]
            vc = (lc != IGNORE_INDEX)
            tgt = lc.clamp_min(0).unsqueeze(1)
            z = F.linear(hc, w_c).float()                                  # [c, V] FP32
            if cap and cap > 0:
                t = torch.tanh(z / cap)
                logits = cap * t
            else:
                t, logits = None, z
            lse = torch.logsumexp(logits, dim=-1)
            loss_sum += ((lse - logits.gather(1, tgt).squeeze(1)) * vc).sum()
            if not (need_h or need_w):
                continue
            # dL_sum/dlogits = softmax - onehot (valid rows only); chain through the soft-cap
            g = torch.exp(logits - lse.unsqueeze(1))
            g.scatter_add_(1, tgt, -torch.ones_like(tgt, dtype=g.dtype))
            g.mul_(vc.unsqueeze(1))
            if t is not None:
                g.mul_(1.0 - t * t)
            del z, logits, t
            if need_h:
                rs = g.abs().sum(dim=1).max()
                grad_h[i:i + chunk_tokens] = _safe_mm(g, w_c, w_absmax, rs, cdt)          # [c, d]
            if need_w:
                cs = g.abs().sum(dim=0).max()
                grad_w += _safe_mm(g.t(), hc, hc.abs().max().float(), cs, cdt)        # [V, d]

        ctx.save_for_backward(grad_h if need_h else torch.empty(0),
                              grad_w if need_w else torch.empty(0), n_valid)
        ctx.h_dtype, ctx.w_dtype = h.dtype, w.dtype
        return loss_sum / n_valid

    @staticmethod
    def backward(ctx, grad_out):
        grad_h, grad_w, n_valid = ctx.saved_tensors
        s = grad_out.float() / n_valid
        gh = (grad_h * s).to(ctx.h_dtype) if ctx.needs_input_grad[0] else None
        gw = (grad_w * s).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
        return gh, gw, None, None, None


def fused_lm_loss(h: torch.Tensor, w: torch.Tensor, labels: torch.Tensor, cap: float,
                  chunk_tokens: int = 4096) -> torch.Tensor:
    d = h.shape[-1]
    return FusedLinearCrossEntropy.apply(h.reshape(-1, d), w, labels.reshape(-1), float(cap or 0.0),
                                         int(chunk_tokens))


def lm_loss(h: torch.Tensor, w: torch.Tensor, labels: torch.Tensor, cap: float,
            impl: str = "fused", chunk_tokens: int = 4096) -> torch.Tensor:
    if impl == "fused":
        return fused_lm_loss(h, w, labels, cap, chunk_tokens)
    return chunked_lm_loss(h, w, labels, cap, chunk_tokens)
