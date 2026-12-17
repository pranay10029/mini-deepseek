"""
model/moe.py — DeepSeekMoE with auxiliary-loss-free load balancing (DeepSeek-V3 Sec. 2.1.2).

Routing (per token u_t, computed in FP32 with autocast disabled)
---------------------------------------------------------------
    s_{i,t}  = sigmoid(u_t . e_i)                          affinity to expert centroid e_i
    idx_t    = TopK(s_{i,t} + b_i, K)                      bias b only affects SELECTION
    g_{i,t}  = s_{i,t} / sum_{j in idx_t} s_{j,t}          gates use UNBIASED scores
    h'_t     = u_t + sum_s FFN^(s)(u_t) + sum_{i in idx_t} g_{i,t} FFN^(r)_i(u_t)
               (the residual "u_t +" is added by the TransformerBlock)

Bias update (no autograd, after optimizer.step())
-------------------------------------------------
    c_i  = tokens routed to expert i, accumulated over ALL micro-batches of the step,
           then all_reduce(SUM) across DDP ranks (done once for all layers in DeepSeekV3Mini)
    b_i <- b_i + gamma * sign(mean(c) - c_i)
    gamma = 1e-3, linearly annealed to 0 over the final 15% of training (gamma_schedule)

Balancing modes (ablation row 2)
--------------------------------
    "aux_free": bias updates + V3's tiny complementary sequence-wise balance loss (alpha = 1e-4)
    "aux_loss": no bias updates; classic batch-level balance loss (alpha = 1e-2), same formula

Expert execution (cfg.moe_impl; identical math, identical checkpoint layout)
-------------------------------------------------------------------------------
Routed expert weights are STACKED parameters: w13 [E, d, 2f] (gate|up fused) and w2 [E, f, d].
* "loop"  : sort token-slots by expert, one (gate_up, down) matmul pair per expert on its slice.
* "bmm"   : scatter slots into a zero-padded [E, C, d] buffer (C = max tokens on any expert) and
            run ONE batched matmul pair for all experts. If routing is so skewed that the padded
            slots exceed `moe_pad_limit` x the real slots (e.g. a fresh router at step 1), that call
            falls back to "loop", which bounds the extra memory padding can cost.
* "dense" : (automatic, no-grad calls with <= moe_dense_decode_tokens tokens, i.e. generation)
            every expert runs on every token in one bmm and the chosen outputs are gathered.
            No sorting and no host sync; E/K x the expert FLOPs, which is negligible at decode sizes.

Implementation notes
--------------------
* All E experts take part in every training forward, even with 0 tokens (zero rows in "bmm",
  empty slices in "loop"), so each gets a (zero) gradient. DDP never sees an unused parameter
  and find_unused_parameters=False is safe.
* No atomic index_add_ anywhere: slots are scattered/gathered with unique indices, so the MoE
  forward and backward are deterministic (needed for bit-identical resume).
* Token counts are a plain tensor attribute, NOT a registered buffer. DDP's buffer broadcast
  would otherwise overwrite rank-1 counts with rank-0 counts at every forward.
* Counts are only tracked in training mode. Do not combine with activation checkpointing, which
  re-runs the forward and would double-count (this project does not use it).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from model.common import SwiGLU, autocast_compute_dtype


def gamma_schedule(step: int, total_steps: int, gamma: float = 1e-3, anneal_frac: float = 0.15) -> float:
    """Bias update speed: constant gamma, then linear anneal to 0 over the final `anneal_frac` of training."""
    start = int(total_steps * (1.0 - anneal_frac))
    if step < start:
        return gamma
    if step >= total_steps:
        return 0.0
    return gamma * (1.0 - (step - start) / max(1, total_steps - start))


def balance_loss(scores: torch.Tensor, topk_idx: torch.Tensor, n_experts: int, k: int) -> torch.Tensor:
    """
    DeepSeek-V3 balance loss (eqs. 17-20), averaged over the leading "sequence" dimension.
        scores   : [S, T, E] fp32 sigmoid affinities
        topk_idx : [S, T, K]
        f_i = E / (K T) * sum_t 1[i in TopK_t]      P_i = mean_t s_{i,t} / sum_j s_{j,t}
        L   = mean_S sum_i f_i P_i                  (== 1 at perfect balance)
    Pass [B, T, E] for the sequence-wise variant, [1, B*T, E] for the batch-level variant.
    """
    S, T, E = scores.shape
    hit = torch.zeros_like(scores).scatter_(-1, topk_idx, 1.0)
    f = hit.sum(dim=1) * (n_experts / (k * T))                        # [S, E] (no grad)
    p = (scores / scores.sum(dim=-1, keepdim=True)).mean(dim=1)       # [S, E]
    return (f * p).sum(dim=-1).mean()


class Router(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n_experts, self.top_k = cfg.n_routed_experts, cfg.top_k
        self.centroids = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.d_model))
        nn.init.normal_(self.centroids, std=cfg.init_std)
        self.register_buffer("expert_bias", torch.zeros(cfg.n_routed_experts))   # persistent -> checkpointed
        self.track_counts = True
        self._counts: Optional[torch.Tensor] = None                              # see module docstring

    # ---- counts -------------------------------------------------------------
    @property
    def token_counts(self) -> torch.Tensor:
        if self._counts is None or self._counts.device != self.centroids.device:
            self._counts = torch.zeros(self.n_experts, device=self.centroids.device, dtype=torch.float32)
        return self._counts

    def reset_counts(self) -> None:
        if self._counts is not None:
            self._counts.zero_()

    @torch.no_grad()
    def apply_bias_update(self, global_counts: torch.Tensor, gamma: float) -> None:
        """b_i += gamma * sign(mean(c) - c_i). `global_counts` must already be all-reduced."""
        if gamma <= 0 or self.cfg.balance_mode != "aux_free":
            return
        c = global_counts.float()
        self.expert_bias.add_(gamma * torch.sign(c.mean() - c).to(self.expert_bias.dtype))

    # ---- routing --------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: [..., d]. Returns (topk_idx [..., K] long, gates [..., K] fp32, scores [..., E] fp32).
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = torch.sigmoid(F.linear(x.float(), self.centroids.float()))           # [..., E]
            if self.cfg.balance_mode == "aux_free":
                select = scores.detach() + self.expert_bias.float()
            else:
                select = scores.detach()
            topk_idx = select.topk(self.top_k, dim=-1).indices                            # [..., K]
            gates = scores.gather(-1, topk_idx)
            gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            gates = gates * self.cfg.routed_scaling_factor
        if self.training and self.track_counts:
            with torch.no_grad():
                self.token_counts.add_(torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float())
        return topk_idx, gates, scores


class DeepSeekMoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        E, d, f = cfg.n_routed_experts, cfg.d_model, cfg.expert_intermediate_dim
        out_std = cfg.init_std / (2 * cfg.n_layers) ** 0.5
        # shared experts fused into a single SwiGLU of width n_shared * expert_dim (identical param count)
        self.shared = SwiGLU(d, cfg.n_shared_experts * f, cfg.init_std, out_std)
        # routed experts, stacked: w13[e] = [W_gate_e | W_up_e] (in x out), w2[e] = W_down_e (in x out)
        self.w13 = nn.Parameter(torch.empty(E, d, 2 * f))
        self.w2 = nn.Parameter(torch.empty(E, f, d))
        nn.init.normal_(self.w13, std=cfg.init_std)
        nn.init.normal_(self.w2, std=out_std)
        self.router = Router(cfg)
        self.last_impl: str = ""                 # "loop" | "bmm" | "dense" (introspection for benchmarks)
        self.last_pad_ratio: float = 0.0         # padded slots / real slots of the last bmm decision

    # ---- expert execution paths -------------------------------------------------------
    @staticmethod
    def _swiglu(h13: torch.Tensor) -> torch.Tensor:
        gate, up = h13.chunk(2, dim=-1)
        return F.silu(gate) * up

    def _run_loop(self, x_slots: torch.Tensor, counts: list) -> torch.Tensor:
        """x_slots [N*K, d] sorted by expert -> y_sorted [N*K, d]."""
        # unbind once: its backward is ONE stack of the per-expert grads. Indexing self.w13[e] instead
        # would allocate a zero-filled full [E, d, 2f] gradient per expert (measured ~8% slower on T4).
        w13s, w2s = self.w13.unbind(0), self.w2.unbind(0)
        outs, start = [], 0
        for e, n in enumerate(counts):                                 # every expert runs (n may be 0)
            xe = x_slots[start:start + n]
            outs.append(torch.matmul(self._swiglu(torch.matmul(xe, w13s[e])), w2s[e]))
            start += n
        return torch.cat(outs, dim=0)

    def _run_bmm(self, x_slots: torch.Tensor, sorted_e: torch.Tensor, pos: torch.Tensor, C: int) -> torch.Tensor:
        """Scatter slots into a zero-padded [E, C, d] buffer, one batched matmul pair, gather back."""
        E, d = self.cfg.n_routed_experts, x_slots.shape[-1]
        buf = x_slots.new_zeros(E, C, d).index_put((sorted_e, pos), x_slots)
        y = torch.bmm(self._swiglu(torch.bmm(buf, self.w13)), self.w2)       # [E, C, d]
        return y[sorted_e, pos]                                             # [N*K, d]

    def _run_dense(self, flat_x: torch.Tensor, topk_idx: torch.Tensor) -> torch.Tensor:
        """All experts on all tokens; returns [N, K, d] already in (token, k) order."""
        N, d = flat_x.shape
        E = self.cfg.n_routed_experts
        xe = flat_x.unsqueeze(0).expand(E, N, d)
        y_all = torch.bmm(self._swiglu(torch.bmm(xe, self.w13)), self.w2)   # [E, N, d]
        return y_all[topk_idx, torch.arange(N, device=flat_x.device).unsqueeze(1)]

    # ---- forward ------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x: [B, T, d] (pre-normed). Returns (shared + routed output [B, T, d], aux loss or None)."""
        B, T, d = x.shape
        N, K, E = B * T, self.cfg.top_k, self.cfg.n_routed_experts
        topk_idx, gates, scores = self.router(x)                       # [B,T,K], [B,T,K], [B,T,E]
        topk_idx = topk_idx.reshape(N, K)
        cdt = autocast_compute_dtype(x)
        flat_x = x.reshape(N, d).to(cdt)                               # cast once (halves buffer memory)

        if (not torch.is_grad_enabled() and 0 < N <= self.cfg.moe_dense_decode_tokens):
            y = self._run_dense(flat_x, topk_idx)                      # [N, K, d]
            self.last_impl = "dense"
        else:
            flat_idx = topk_idx.reshape(-1)                            # [N*K]
            order = torch.argsort(flat_idx, stable=True)
            sorted_e = flat_idx[order]
            x_slots = flat_x[order // K]                               # [N*K, d] grouped by expert
            counts_t = torch.bincount(flat_idx, minlength=E)
            use_bmm = False
            if self.cfg.moe_impl == "bmm":
                C = int(counts_t.max())                                # one host sync per layer
                self.last_pad_ratio = E * C / max(1, N * K)
                use_bmm = self.last_pad_ratio <= self.cfg.moe_pad_limit
            if use_bmm:
                starts = torch.cumsum(counts_t, 0) - counts_t
                pos = torch.arange(N * K, device=x.device) - starts[sorted_e]
                y_sorted = self._run_bmm(x_slots, sorted_e, pos, C)
                self.last_impl = "bmm"
            else:
                y_sorted = self._run_loop(x_slots, counts_t.tolist())
                self.last_impl = "loop"
            y = torch.empty_like(y_sorted).index_copy(0, order, y_sorted).view(N, K, d)

        routed = (y.float() * gates.reshape(N, K, 1)).sum(dim=1)
        out = self.shared(x).float() + routed.view(B, T, d)

        aux = None
        if self.training and torch.is_grad_enabled():
            if self.cfg.balance_mode == "aux_free" and self.cfg.seq_aux_alpha > 0:
                aux = self.cfg.seq_aux_alpha * balance_loss(scores, topk_idx.view(B, T, K), E, K)
            elif self.cfg.balance_mode == "aux_loss" and self.cfg.aux_loss_alpha > 0:
                aux = self.cfg.aux_loss_alpha * balance_loss(scores.reshape(1, N, E),
                                                             topk_idx.view(1, N, K), E, K)
        return out.to(x.dtype), aux


@torch.no_grad()
def load_balance_stats(counts: torch.Tensor, biases: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """
    counts: [L, E] global token counts per MoE layer for one optimizer step.
    MaxVio = (max_i c_i - mean c) / mean c (Loss-Free Balancing paper); 0 = perfectly balanced.
    """
    c = counts.float()
    mean = c.mean(dim=-1).clamp_min(1e-9)
    maxvio = (c.max(dim=-1).values - mean) / mean
    stats = {
        "moe/maxvio_mean": maxvio.mean().item(),
        "moe/maxvio_max": maxvio.max().item(),
        "moe/max_over_mean": (c.max(dim=-1).values / mean).mean().item(),
        "moe/min_over_mean": (c.min(dim=-1).values / mean).mean().item(),
        "moe/dead_experts": int((c == 0).sum().item()),
    }
    for i, v in enumerate(maxvio.tolist()):
        stats[f"moe/maxvio_layer{i}"] = v
    if biases is not None:
        stats["moe/bias_abs_mean"] = biases.abs().mean().item()
        stats["moe/bias_range"] = (biases.max(dim=-1).values - biases.min(dim=-1).values).mean().item()
    return stats
