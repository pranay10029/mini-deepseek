"""
model/mla.py — DeepSeek-V3 Multi-Head Latent Attention (MLA) with decoupled RoPE.

Notation (DeepSeek-V3 paper, Sec. 2.1.1)
----------------------------------------
    c_t^Q  = RMSNorm(W^DQ  h_t)                 [d_c']        query latent
    q_t^C  = W^UQ c_t^Q                         [H * d_nope]  content queries
    q_t^R  = RoPE(W^QR c_t^Q)                   [H * d_rope]  per-head rotary queries
    c_t^KV = RMSNorm(W^DKV h_t)                 [d_c]         <- cached
    k_t^R  = RoPE(W^KR h_t)                     [d_rope]      <- cached, shared by all heads
    k_t^C  = W^UK c_t^KV                        [H * d_nope]
    v_t^C  = W^UV c_t^KV                        [H * d_v]
    q_{t,i} = [q^C_{t,i}; q^R_{t,i}],  k_{t,i} = [k^C_{t,i}; k^R_t],  scale = 1/sqrt(d_nope + d_rope)
    u_t    = W^O [o_{t,1}; ... ; o_{t,H}]

Two execution paths (selected by `self.absorbed`)
-------------------------------------------------
1. Unabsorbed (training + reference): up-project the latent cache to full per-head K and V.
2. Absorbed (inference only, `absorb()`):
       q^C_i . k^C_{j,i} = (W^UK_i^T W^UQ_i c^Q_t) . c^KV_j      -> fold W^UK into W^UQ
       W^O_i W^UV_i (sum_j p_ij c^KV_j)                          -> fold W^UV into W^O
   Attention then runs directly over the cached latents (MQA with one shared key [c^KV; k^R] of
   width d_c + d_rope and value c^KV of width d_c). The cache is NEVER up-projected, which is what
   makes the latent-only KV cache fast during long batched GRPO rollouts.

KV cache
--------
Only (c^KV, k^R) are cached: (d_c + d_rope) values/token/layer = 160 vs 2*H*... = 1280 for standard
MHA with the same head dims (8x smaller).

Masking (the `is_causal` trap)
------------------------------
F.scaled_dot_product_attention(is_causal=True) aligns the causal mask to the TOP-LEFT corner when
q_len != kv_len. With a KV cache that is wrong (a chunk of new queries would only see the first keys).
We therefore use `is_causal=True` only when there is no past, and build an explicit offset mask
(`build_attention_mask`) for chunked prefill / padded batches.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from model.common import RMSNorm, RotaryEmbedding, apply_rotary


# =============================================================================
# Compressed KV cache
# =============================================================================
class MLAKVCache:
    """
    Per-layer compressed cache, pre-allocated to `max_len` on first use.
        c_kv   : [B, max_len, d_c]     (post-RMSNorm latent)
        k_rope : [B, max_len, d_rope]  (already rotated)
    Every sequence in the batch shares the same cache length; left-padding is handled with
    position_ids + a key-padding mask, not with ragged lengths.
    """

    def __init__(self, max_len: int):
        self.max_len = max_len
        self.c_kv: Optional[torch.Tensor] = None
        self.k_rope: Optional[torch.Tensor] = None
        self.length = 0

    def update(self, c_kv: torch.Tensor, k_rope: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = c_kv.shape
        if self.c_kv is None:
            self.c_kv = c_kv.new_zeros(B, self.max_len, c_kv.shape[-1])
            self.k_rope = k_rope.new_zeros(B, self.max_len, k_rope.shape[-1])
        if self.length + T > self.max_len:
            raise RuntimeError(f"KV cache overflow: {self.length}+{T} > {self.max_len}")
        end = self.length + T
        self.c_kv[:, self.length:end] = c_kv
        self.k_rope[:, self.length:end] = k_rope
        self.length = end
        return self.c_kv[:, :end], self.k_rope[:, :end]

    def reset(self) -> None:
        self.length = 0

    def nbytes(self) -> int:
        if self.c_kv is None:
            return 0
        return (self.c_kv.numel() * self.c_kv.element_size()
                + self.k_rope.numel() * self.k_rope.element_size())


def cache_elems_per_token(cfg: ModelConfig) -> Tuple[int, int]:
    """(MLA latent cache, equivalent standard-MHA cache) elements per token per layer."""
    mla = cfg.d_c + cfg.d_rope
    mha = cfg.n_heads * (cfg.qk_head_dim + cfg.d_v)
    return mla, mha


# =============================================================================
# Masks
# =============================================================================
def build_attention_mask(q_len: int, past_len: int,
                         key_padding_mask: Optional[torch.Tensor] = None,
                         device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Boolean mask (True = may attend) of shape [B|1, 1, q_len, past_len + q_len].

    Query i sits at absolute slot past_len + i and may see key slots j <= past_len + i.
    key_padding_mask: [B, past_len + q_len] bool, True = real token (left-padding -> False).
    The diagonal is always allowed so padded query rows never become all -inf (NaN in softmax);
    their outputs are garbage and must be ignored by the caller (loss mask).
    """
    S = past_len + q_len
    if key_padding_mask is not None:
        device = key_padding_mask.device
    q_pos = torch.arange(past_len, S, device=device).unsqueeze(1)      # [T, 1]
    k_pos = torch.arange(S, device=device).unsqueeze(0)                # [1, S]
    causal = k_pos <= q_pos                                            # [T, S]
    if key_padding_mask is None:
        return causal[None, None]
    assert key_padding_mask.shape[-1] == S, (key_padding_mask.shape, S)
    mask = causal[None] & key_padding_mask[:, None, :].bool()          # [B, T, S]
    mask = mask | (k_pos == q_pos)[None]                               # keep diagonal
    return mask[:, None]                                               # [B, 1, T, S]


def eager_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    attn_mask: Optional[torch.Tensor], is_causal: bool, scale: float) -> torch.Tensor:
    """Reference attention with an fp32 softmax (used for debugging / numerics tests)."""
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    T, S = q.shape[-2], k.shape[-2]
    if is_causal:
        attn_mask = build_attention_mask(T, S - T, device=q.device)
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v.float()).to(q.dtype)


# =============================================================================
# Multi-Head Latent Attention
# =============================================================================
class MultiHeadLatentAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int = 0, attn_impl: str = "sdpa"):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.attn_impl = attn_impl                         # "sdpa" | "eager"
        H, d = cfg.n_heads, cfg.d_model
        self.n_heads, self.d_nope, self.d_rope, self.d_v, self.d_c = H, cfg.d_nope, cfg.d_rope, cfg.d_v, cfg.d_c
        self.scale = cfg.attn_scale                        # 1/sqrt(d_nope + d_rope)

        # --- query path -------------------------------------------------------
        self.w_dq = nn.Linear(d, cfg.d_c_prime, bias=False)              # W^DQ
        self.q_norm = RMSNorm(cfg.d_c_prime, cfg.rms_norm_eps)
        self.w_uq = nn.Linear(cfg.d_c_prime, H * cfg.d_nope, bias=False)  # W^UQ
        self.w_qr = nn.Linear(cfg.d_c_prime, H * cfg.d_rope, bias=False)  # W^QR
        # --- key/value path -----------------------------------------------------
        self.w_dkv = nn.Linear(d, cfg.d_c, bias=False)                   # W^DKV
        self.kv_norm = RMSNorm(cfg.d_c, cfg.rms_norm_eps)
        self.w_kr = nn.Linear(d, cfg.d_rope, bias=False)                 # W^KR
        self.w_uk = nn.Linear(cfg.d_c, H * cfg.d_nope, bias=False)       # W^UK
        self.w_uv = nn.Linear(cfg.d_c, H * cfg.d_v, bias=False)          # W^UV
        # --- output ---------------------------------------------------------------
        self.w_o = nn.Linear(H * cfg.d_v, d, bias=False)                 # W^O

        self.rotary = RotaryEmbedding(cfg.d_rope, cfg.rope_theta)
        self.absorbed = False
        self.reset_parameters()

    # ------------------------------------------------------------------------
    @torch.no_grad()
    def reset_parameters(self) -> None:
        std = self.cfg.init_std
        for lin in (self.w_dq, self.w_uq, self.w_qr, self.w_dkv, self.w_kr, self.w_uk, self.w_uv):
            nn.init.normal_(lin.weight, mean=0.0, std=std)
        # GPT-2 style residual-branch scaling
        nn.init.normal_(self.w_o.weight, mean=0.0, std=std / math.sqrt(2 * self.cfg.n_layers))
        if self.absorbed:
            self.absorb()

    # ------------------------------------------------------------------------
    # Weight absorption (inference only)
    # ------------------------------------------------------------------------
    @torch.no_grad()
    def absorb(self) -> None:
        """
        Precompute (in fp32, then cast to the weight dtype):
            W_qa[h] = W^UK_h^T @ W^UQ_h          [H*d_c, d_c']
            W_oa[:, h] = W^O_h @ W^UV_h          [d_model, H*d_c]
        Must be re-run whenever the weights change (e.g. after each GRPO policy update).
        """
        H, dn, dv, dc = self.n_heads, self.d_nope, self.d_v, self.d_c
        d, dcp = self.cfg.d_model, self.cfg.d_c_prime
        w_uq = self.w_uq.weight.float().view(H, dn, dcp)
        w_uk = self.w_uk.weight.float().view(H, dn, dc)
        w_qa = torch.einsum("hnc,hnp->hcp", w_uk, w_uq).reshape(H * dc, dcp)
        w_uv = self.w_uv.weight.float().view(H, dv, dc)
        w_o = self.w_o.weight.float().view(d, H, dv)
        w_oa = torch.einsum("dhv,hvc->dhc", w_o, w_uv).reshape(d, H * dc)
        dtype = self.w_o.weight.dtype
        self.register_buffer("w_q_absorbed", w_qa.to(dtype).contiguous(), persistent=False)
        self.register_buffer("w_o_absorbed", w_oa.to(dtype).contiguous(), persistent=False)
        self.absorbed = True

    def unabsorb(self) -> None:
        for name in ("w_q_absorbed", "w_o_absorbed"):
            if name in self._buffers:
                del self._buffers[name]
        self.absorbed = False

    # ------------------------------------------------------------------------
    def _attend(self, q, k, v, attn_mask, is_causal) -> torch.Tensor:
        if self.attn_impl == "eager":
            return eager_attention(q, k, v, attn_mask, is_causal, self.scale)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                              is_causal=is_causal, scale=self.scale)

    def _attend_padded(self, q, k, v, attn_mask, is_causal) -> torch.Tensor:
        """
        cfg.attn_pad_v: zero-pad V's head dim up to the q/k head dim before SDPA and slice the
        output back. Exact (padded columns are zero in, zero out); lets SDPA pick a fused kernel
        that needs equal q/k/v head dims instead of falling back to the math kernel.
        """
        dv, dqk = v.shape[-1], q.shape[-1]
        if self.cfg.attn_pad_v and dv < dqk:
            o = self._attend(q, k, F.pad(v, (0, dqk - dv)), attn_mask, is_causal)
            return o[..., :dv]
        return self._attend(q, k, v, attn_mask, is_causal)

    @staticmethod
    def _resolve_mask(attn_mask, T: int, past: int, device) -> Tuple[Optional[torch.Tensor], bool]:
        if attn_mask is not None:
            return attn_mask, False
        if past == 0:
            return None, T > 1                 # plain causal: square, safe to use is_causal
        if T == 1:
            return None, False                 # single new token attends to everything cached
        return build_attention_mask(T, past, device=device), False   # chunked prefill

    # ------------------------------------------------------------------------
    def forward(self, x: torch.Tensor,
                position_ids: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None,
                cache: Optional[MLAKVCache] = None) -> torch.Tensor:
        """
        x            : [B, T, d_model] (already pre-normed by the block)
        position_ids : [B, T] long; default = past_len + arange(T)
        attn_mask    : optional bool [B|1, 1, T, past+T] from build_attention_mask (needed for padding)
        cache        : optional MLAKVCache, updated in place
        """
        if self.absorbed and self.training and torch.is_grad_enabled():
            raise RuntimeError("Absorbed MLA is inference-only; call unabsorb() before training.")
        B, T, _ = x.shape
        H = self.n_heads
        past = cache.length if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past, past + T, device=x.device).unsqueeze(0).expand(B, T)
        cos, sin = self.rotary(position_ids)                               # [B, T, d_rope] fp32

        # queries
        c_q = self.q_norm(self.w_dq(x))                                    # [B, T, d_c']
        q_rope = self.w_qr(c_q).view(B, T, H, self.d_rope).transpose(1, 2)
        q_rope = apply_rotary(q_rope, cos[:, None], sin[:, None])          # [B, H, T, d_rope]

        # compressed key/value latents (the only things cached)
        c_kv = self.kv_norm(self.w_dkv(x))                                 # [B, T, d_c]
        k_rope = apply_rotary(self.w_kr(x), cos, sin)                      # [B, T, d_rope]
        if cache is not None:
            c_kv, k_rope = cache.update(c_kv, k_rope)                      # [B, S, *]

        mask, is_causal = self._resolve_mask(attn_mask, T, past, x.device)
        if self.absorbed:
            return self._forward_absorbed(c_q, q_rope, c_kv, k_rope, mask, is_causal)
        return self._forward_full(c_q, q_rope, c_kv, k_rope, mask, is_causal)

    # ------------------------------------------------------------------------
    def _forward_full(self, c_q, q_rope, c_kv, k_rope, mask, is_causal) -> torch.Tensor:
        B, H, T, _ = q_rope.shape
        S = c_kv.shape[1]
        q_nope = self.w_uq(c_q).view(B, T, H, self.d_nope).transpose(1, 2)
        k_nope = self.w_uk(c_kv).view(B, S, H, self.d_nope).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, S, H, self.d_v).transpose(1, 2)        # [B, H, S, d_v]
        dt = q_nope.dtype
        q = torch.cat([q_nope, q_rope.to(dt)], dim=-1)                     # [B, H, T, d_nope+d_rope]
        k = torch.cat([k_nope, k_rope.to(dt)[:, None].expand(B, H, S, self.d_rope)], dim=-1)
        o = self._attend_padded(q, k, v.to(dt), mask, is_causal)           # [B, H, T, d_v]
        o = o.transpose(1, 2).reshape(B, T, H * self.d_v)
        return self.w_o(o)

    def _forward_absorbed(self, c_q, q_rope, c_kv, k_rope, mask, is_causal) -> torch.Tensor:
        B, H, T, _ = q_rope.shape
        S = c_kv.shape[1]
        dc = self.d_c
        q_lat = F.linear(c_q, self.w_q_absorbed).view(B, T, H, dc).transpose(1, 2)   # [B, H, T, d_c]
        dt = q_lat.dtype
        q = torch.cat([q_lat, q_rope.to(dt)], dim=-1)                                # [B, H, T, d_c+d_rope]
        kv = torch.cat([c_kv, k_rope], dim=-1).to(dt)                                # [B, S, d_c+d_rope]
        k = kv[:, None].expand(B, H, S, dc + self.d_rope)                            # shared key (MQA)
        v = c_kv.to(dt)[:, None].expand(B, H, S, dc)                                 # value = latent
        o_lat = self._attend_padded(q, k, v, mask, is_causal)                        # [B, H, T, d_c]
        o_lat = o_lat.transpose(1, 2).reshape(B, T, H * dc)
        return F.linear(o_lat, self.w_o_absorbed)
