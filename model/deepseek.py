"""
model/deepseek.py — the full Mini DeepSeek-V3.

    tokens -> Embedding (tied with the output head)
           -> Layer 0: MLA + dense SwiGLU
           -> Layers 1..7: MLA + DeepSeekMoE   (or dense iso-active SwiGLU when ffn_type="dense")
           -> RMSNorm -> tied output head -> tanh logit soft-cap
           -> [training only] MTP depth-1 module predicting x_{t+2}

Main entry points
-----------------
forward(input_ids, labels=None, ...)        -> dict(loss, main_loss, mtp_loss, aux_loss, logits)
generate(input_ids, attention_mask, ...)    -> batched sampling with the compressed MLA KV cache
update_router_biases(gamma)                 -> ONE all_reduce for all MoE layers, then bias update
strip_mtp()                                 -> drop MTP params for SFT / GRPO / inference
absorb_attention() / unabsorb_attention()   -> MLA weight absorption for fast decoding
param_groups(weight_decay)                  -> AdamW groups (no decay on norms / embeddings / centroids)

Loss memory
-----------
At seq 1024, micro-batch 16 and vocab 16384, full FP32 logits would be ~1 GB per micro-batch.
model/loss.py never materialises them: "fused" (default) computes loss + gradients chunk by chunk
in the forward pass, "chunked" recomputes each chunk under activation checkpointing.

Performance
-----------
compile_regions() torch.compiles attention, norms and dense/shared FFNs in place (state_dict keys
unchanged); the MoE dispatch stays eager because its shapes are data-dependent. generate() always
runs eagerly.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from model.block import TransformerBlock
from model.common import RMSNorm
from model.loss import IGNORE_INDEX, lm_loss, softcap_logits  # noqa: F401  (re-exported)
from model.mla import MLAKVCache, build_attention_mask
from model.moe import DeepSeekMoE, Router, load_balance_stats
from model.mtp import MTPModule

# =============================================================================
# Sampling
# =============================================================================
def sample_next_token(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0,
                      generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """logits: [B, V] -> token ids [B]. temperature == 0 means greedy."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = probs.sort(dim=-1, descending=True)
        drop = (sp.cumsum(dim=-1) - sp) > top_p
        sp = sp.masked_fill(drop, 0.0)
        choice = torch.multinomial(sp / sp.sum(dim=-1, keepdim=True), 1, generator=generator)
        return si.gather(-1, choice).squeeze(-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


# =============================================================================
# Model
# =============================================================================
class DeepSeekV3Mini(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=cfg.init_std)
        self.layers = nn.ModuleList(TransformerBlock(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=cfg.init_std)
        self.mtp = (nn.ModuleList(MTPModule(cfg, k) for k in range(1, cfg.mtp_depth + 1))
                    if cfg.use_mtp else None)

    # ------------------------------------------------------------------------
    # Properties / bookkeeping
    # ------------------------------------------------------------------------
    @property
    def head_weight(self) -> torch.Tensor:
        return self.embed.weight if self.lm_head is None else self.lm_head.weight

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())          # tied weight counted once

    def routers(self) -> List[Router]:
        return [blk.ffn.router for blk in self.layers if isinstance(blk.ffn, DeepSeekMoE)]

    def strip_mtp(self) -> int:
        """Delete MTP modules (after pretraining). Returns the number of parameters removed."""
        if self.mtp is None:
            return 0
        n = sum(p.numel() for p in self.mtp.parameters())
        self.mtp = None
        self.cfg = replace(self.cfg, use_mtp=False)
        return n

    def set_router_tracking(self, enabled: bool) -> None:
        """Disable token counting (SFT / GRPO, where expert_bias stays frozen)."""
        for r in self.routers():
            r.track_counts = enabled
            r.reset_counts()

    def absorb_attention(self) -> None:
        for blk in self.layers:
            blk.attn.absorb()

    def unabsorb_attention(self) -> None:
        for blk in self.layers:
            blk.attn.unabsorb()

    def compile_regions(self, **compile_kwargs) -> int:
        """
        In-place torch.compile (nn.Module.compile, so state_dict keys do not change) of every
        statically-shaped region: final norm, and per block the two RMSNorms, MLA, and the dense FFN
        (or the MoE's shared expert). Router + routed-expert dispatch stay eager. Returns #regions.
        """
        regions = [self.norm]
        blocks = list(self.layers) + ([m.block for m in self.mtp] if self.mtp is not None else [])
        for blk in blocks:
            regions += [blk.attn_norm, blk.attn, blk.ffn_norm, blk.ffn.shared if blk.is_moe else blk.ffn]
        if self.mtp is not None:
            for m in self.mtp:
                regions += [m.norm_h, m.norm_emb, m.final_norm]
        for r in regions:
            r.compile(**compile_kwargs)
        return len(regions)

    def param_groups(self, weight_decay: float) -> List[Dict]:
        """No weight decay on 1-D params (norms), the (tied) embedding, or router centroids."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or name.startswith("embed.") or name.endswith("router.centroids"):
                no_decay.append(p)
            else:
                decay.append(p)
        return [{"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0}]

    # ------------------------------------------------------------------------
    # Load balancing
    # ------------------------------------------------------------------------
    @torch.no_grad()
    def update_router_biases(self, gamma: float) -> Dict[str, float]:
        """
        Call once per optimizer step, AFTER optimizer.step(). Stacks every MoE layer's local
        token counts into one [L, E] tensor, all-reduces it once across DDP ranks, applies
        b_i += gamma * sign(mean - c_i) per layer, resets the counts and returns logging stats.
        Runs even when GradScaler skipped the step: the routing counts are still valid.
        """
        routers = self.routers()
        if not routers:
            return {}
        counts = torch.stack([r.token_counts for r in routers])            # [L, E]
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        for r, c in zip(routers, counts):
            r.apply_bias_update(c, gamma)
            r.reset_counts()
        biases = torch.stack([r.expert_bias for r in routers])
        stats = load_balance_stats(counts, biases)
        stats["moe/gamma"] = gamma
        stats["moe/tokens_routed"] = counts[0].sum().item()
        return stats

    # ------------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------------
    def trunk(self, input_ids: torch.Tensor,
              position_ids: Optional[torch.Tensor] = None,
              attn_mask: Optional[torch.Tensor] = None,
              caches: Optional[List[MLAKVCache]] = None):
        """Returns (pre-final-norm hidden [B, T, d], summed aux loss or None)."""
        x = self.embed(input_ids)
        aux_total = None
        for i, blk in enumerate(self.layers):
            x, aux = blk(x, position_ids=position_ids, attn_mask=attn_mask,
                         cache=caches[i] if caches is not None else None)
            if aux is not None:
                aux_total = aux if aux_total is None else aux_total + aux
        return x, aux_total

    def logits(self, h_normed: torch.Tensor) -> torch.Tensor:
        """FP32, soft-capped logits from final-normed hidden states."""
        return softcap_logits(F.linear(h_normed, self.head_weight).float(), self.cfg.logit_softcap)

    def mtp_hiddens(self, h_trunk: torch.Tensor, input_ids: torch.Tensor) -> List[torch.Tensor]:
        """Final-normed MTP hidden states; depth k has length T-k and predicts labels[:, k:]."""
        outs, h_prev = [], h_trunk
        for k, module in enumerate(self.mtp, start=1):
            h_prev = module(h_prev[:, :-1], self.embed(input_ids[:, k:]))
            outs.append(module.final_norm(h_prev))
        return outs

    def forward(self, input_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None,
                caches: Optional[List[MLAKVCache]] = None,
                mtp_lambda: float = 0.0,
                return_logits: bool = False,
                last_only: bool = False,
                return_token_logprobs: bool = False) -> Dict[str, Optional[torch.Tensor]]:
        """
        input_ids      : [B, T]
        labels         : [B, T] next-token targets (already shifted), -100 = ignore
        attention_mask : [B, past+T] bool, True = real token (left-padded batches, GRPO).
                         Not needed for packed pretraining or right-padded SFT.
        position_ids   : [B, T]; derived from attention_mask if omitted
        caches         : one MLAKVCache per layer (generation)
        mtp_lambda     : weight of the MTP loss (0 disables the MTP forward)
        return_token_logprobs: out["token_logprobs"][b, t] = log p(input_ids[b, t+1] | input_ids[b, :t+1])
                         in FP32 with the same soft-cap as the loss ([B, T-1]); used by GRPO, and computed
                         inside forward so it runs through the DDP wrapper (gradient sync).
        """
        B, T = input_ids.shape
        past = caches[0].length if caches else 0
        attn_mask = None
        if attention_mask is not None:
            attention_mask = attention_mask.bool()
            if position_ids is None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, past:]
            if not bool(attention_mask.all()):
                attn_mask = build_attention_mask(T, past, attention_mask)

        h_trunk, aux = self.trunk(input_ids, position_ids, attn_mask, caches)
        h = self.norm(h_trunk[:, -1:] if last_only else h_trunk)
        out: Dict[str, Optional[torch.Tensor]] = {"aux_loss": aux, "main_loss": None,
                                                  "mtp_loss": None, "loss": None, "logits": None}

        if labels is not None:
            cap, impl, chunk = self.cfg.logit_softcap, self.cfg.loss_impl, self.cfg.loss_chunk_tokens
            main = lm_loss(h, self.head_weight, labels, cap, impl, chunk)
            loss = main if aux is None else main + aux
            if self.mtp is not None and mtp_lambda > 0:
                if attention_mask is not None:
                    raise ValueError("MTP loss expects packed (unpadded) pretraining batches")
                mtp_losses = [lm_loss(hk, self.head_weight, labels[:, k:], cap, impl, chunk)
                              for k, hk in enumerate(self.mtp_hiddens(h_trunk, input_ids), start=1)]
                mtp = torch.stack(mtp_losses).mean()
                loss = loss + mtp_lambda * mtp
                out["mtp_loss"] = mtp
            out["main_loss"], out["loss"] = main, loss

        if return_logits:
            out["logits"] = self.logits(h)
        if return_token_logprobs:
            logits = self.logits(h[:, :-1])                                   # [B, T-1, V] fp32
            tgt = input_ids[:, 1:].unsqueeze(-1)
            out["token_logprobs"] = logits.gather(-1, tgt).squeeze(-1) - torch.logsumexp(logits, dim=-1)
        return out

    # ------------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor,
                 attention_mask: Optional[torch.Tensor] = None,
                 max_new_tokens: int = 64,
                 temperature: float = 1.0,
                 top_p: float = 1.0,
                 eos_token_id: Optional[int] = None,
                 pad_token_id: int = 0,
                 absorb: bool = True,
                 generator: Optional[torch.Generator] = None,
                 eos_check_every: int = 8) -> torch.Tensor:
        """
        Batched autoregressive sampling with the compressed MLA cache.
        input_ids      : [B, P], LEFT-padded prompts
        attention_mask : [B, P] bool (True = real token); every row needs at least one real token
        Returns [B, P + n] (n <= max_new_tokens). After EOS a row emits pad_token_id.

        Host syncs are kept off the per-token path: decode masks are slices of a precomputed
        key-validity tensor, and the all-finished check runs every `eos_check_every` tokens
        (surplus all-pad columns are trimmed at the end). Compiled regions run eagerly here.
        """
        was_training = self.training
        self.eval()
        if absorb:
            self.absorb_attention()
        try:
            stance = torch.compiler.set_stance("force_eager")
        except (AttributeError, TypeError):
            stance = contextlib.nullcontext()
        try:
            with stance:
                B, P = input_ids.shape
                dev = input_ids.device
                total = P + max_new_tokens
                caches = [MLAKVCache(total) for _ in self.layers]
                if attention_mask is None:
                    attention_mask = torch.ones(B, P, dtype=torch.bool, device=dev)
                attention_mask = attention_mask.bool()
                padded = not bool(attention_mask.all())
                key_valid = torch.ones(B, total, dtype=torch.bool, device=dev)
                key_valid[:, :P] = attention_mask
                pos = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)

                def step(ids, position_ids, attn_mask):
                    h, _ = self.trunk(ids, position_ids, attn_mask, caches)
                    return self.logits(self.norm(h[:, -1]))

                logits = step(input_ids, pos, build_attention_mask(P, 0, attention_mask) if padded else None)
                next_pos = pos[:, -1:] + 1
                finished = torch.zeros(B, dtype=torch.bool, device=dev)
                eos_step = torch.full((B,), max_new_tokens, dtype=torch.long, device=dev)
                new_tokens = []
                for i in range(max_new_tokens):
                    tok = sample_next_token(logits, temperature, top_p, generator)
                    if eos_token_id is not None:
                        tok = torch.where(finished, torch.full_like(tok, pad_token_id), tok)
                        newly = (tok == eos_token_id) & ~finished
                        eos_step = torch.where(newly, torch.full_like(eos_step, i), eos_step)
                        finished |= newly
                    new_tokens.append(tok)
                    if i == max_new_tokens - 1:
                        break
                    if (eos_token_id is not None and (i + 1) % eos_check_every == 0
                            and bool(finished.all())):
                        break
                    S = P + i + 1                                   # keys after appending `tok`
                    mask = key_valid[:, None, None, :S] if padded else None
                    logits = step(tok[:, None], next_pos, mask)
                    next_pos = next_pos + 1
                gen = torch.stack(new_tokens, dim=1)
                if eos_token_id is not None and bool(finished.all()):
                    gen = gen[:, :int(eos_step.max()) + 1]
                return torch.cat([input_ids, gen], dim=1)
        finally:
            if absorb:
                self.unabsorb_attention()
            self.train(was_training)
