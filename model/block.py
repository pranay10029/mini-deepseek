"""
model/block.py — pre-norm Transformer block: x + MLA(norm(x)), then + FFN(norm(x)).

The FFN is either a dense SwiGLU (layer 0, the MTP block, and every layer of the dense
iso-active ablation baseline) or DeepSeekMoE (layers 1..7 by default).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from config import ModelConfig
from model.common import RMSNorm, SwiGLU
from model.mla import MLAKVCache, MultiHeadLatentAttention
from model.moe import DeepSeekMoE


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int, force_dense_dim: Optional[int] = None):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = MultiHeadLatentAttention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        if force_dense_dim is None and cfg.is_moe_layer(layer_idx):
            self.ffn = DeepSeekMoE(cfg)
            self.is_moe = True
        else:
            dim = force_dense_dim if force_dense_dim is not None else cfg.ffn_dim_for_layer(layer_idx)
            out_std = cfg.init_std / (2 * cfg.n_layers) ** 0.5
            self.ffn = SwiGLU(cfg.d_model, dim, cfg.init_std, out_std)
            self.is_moe = False

    def forward(self, x: torch.Tensor,
                position_ids: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None,
                cache: Optional[MLAKVCache] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = x + self.attn(self.attn_norm(x), position_ids=position_ids, attn_mask=attn_mask, cache=cache)
        h = self.ffn_norm(x)
        if self.is_moe:
            y, aux = self.ffn(h)
        else:
            y, aux = self.ffn(h), None
        return x + y, aux
