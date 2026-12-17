"""
model/mtp.py — Sequential Multi-Token Prediction (DeepSeek-V3 Sec. 2.2), depth D = 1 by default.

For depth k (k = 1..D), position t in [0, T-1-k]:
    h'_t^k = M_k [ RMSNorm(h_t^{k-1}) ; RMSNorm(Emb(x_{t+k})) ]        M_k in R^{d x 2d}
    h_t^k  = TRM_k(h'_t^k)                                             one MLA + dense-SwiGLU block
    P^k    = OutHead(RMSNorm(h_t^k))     -> predicts x_{t+k+1}
h_t^0 is the main trunk's final hidden state (before the final norm). Emb and OutHead are the main
model's tied embedding matrix (no duplicate tables).

The MTP modules are only used for the training loss. `DeepSeekV3Mini.strip_mtp()` deletes them, and
`filter_mtp_keys()` drops their weights from a pretraining state_dict so it loads strictly into a
stripped model (SFT / GRPO / inference).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from config import ModelConfig
from model.block import TransformerBlock
from model.common import RMSNorm


class MTPModule(nn.Module):
    def __init__(self, cfg: ModelConfig, depth: int):
        super().__init__()
        self.depth = depth
        self.norm_h = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.norm_emb = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)          # M_k
        nn.init.normal_(self.proj.weight, std=cfg.init_std)
        # layer_idx beyond the trunk; always dense with the layer-0 FFN width
        self.block = TransformerBlock(cfg, layer_idx=cfg.n_layers + depth - 1,
                                      force_dense_dim=cfg.dense_intermediate_dim)
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)

    def forward(self, h_prev: torch.Tensor, emb_next: torch.Tensor) -> torch.Tensor:
        """
        h_prev   : [B, T', d] previous-depth hidden states (positions 0..T'-1)
        emb_next : [B, T', d] Emb(x_{t+k}) for the same positions
        returns  : [B, T', d] h^k (un-normed; apply self.final_norm before the output head)
        """
        x = self.proj(torch.cat([self.norm_h(h_prev), self.norm_emb(emb_next)], dim=-1))
        x, _ = self.block(x)              # causal, positions 0..T'-1
        return x


def filter_mtp_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove MTP weights (keys starting with 'mtp.') from a (possibly DDP/compiled-prefixed) state_dict."""
    out = {}
    for k, v in state_dict.items():
        bare = k
        for prefix in ("module.", "_orig_mod."):
            while bare.startswith(prefix):
                bare = bare[len(prefix):]
        if not bare.startswith("mtp."):
            out[bare] = v
    return out
