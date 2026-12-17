"""
config.py — Single source of truth for the Mini DeepSeek-V3 project.

Contents
--------
* ModelConfig        : architecture hyper-parameters (+ the 3 architectural ablation switches)
* TrainConfig        : shared training/runtime settings (WSD schedule, checkpointing, HF Hub sync)
* PretrainConfig / SFTConfig / GRPOConfig : stage-specific defaults
* count_parameters() : analytic total / active parameter counter (verified against real modules in tests)
* resolve_precision(): hardware-aware AMP policy (bf16 on Ampere+, fp16 + GradScaler on Turing/T4)
* detect_environment() / default_ckpt_dir(): Kaggle vs. Colab vs. local paths

Ablation table switches
-----------------------
  Row 1  Dense iso-active baseline vs DeepSeekMoE  -> ModelConfig.ffn_type   = "dense" | "moe"
  Row 2  Aux-loss vs aux-loss-free routing         -> ModelConfig.balance_mode = "aux_loss" | "aux_free"
  Row 3  MTP on vs off                             -> ModelConfig.use_mtp    = True | False
  Row 4  SFT vs SFT + Dr.GRPO/DAPO                 -> a training-stage choice (train_grpo.py), not a model flag
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional

import torch


# =============================================================================
# Model
# =============================================================================
@dataclass
class ModelConfig:
    # ---- vocabulary / trunk --------------------------------------------------
    vocab_size: int = 16384           # 16k byte-level BPE, single-digit splitting; fits uint16 memmaps
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    max_seq_len: int = 1024           # pretrain AND rollouts at <=1024 -> no RoPE extrapolation
    tie_embeddings: bool = True       # lm_head.weight is embed_tokens.weight (MTP reuses both)
    rms_norm_eps: float = 1e-6
    init_std: float = 0.02
    logit_softcap: float = 30.0       # tanh soft-cap on final logits (0 disables); replaces hard clamping

    # ---- Multi-Head Latent Attention ----------------------------------------
    d_c: int = 128                    # KV compression latent dim
    d_c_prime: int = 256              # query compression latent dim
    d_rope: int = 32                  # decoupled RoPE head dim (shared single-head key)
    d_nope: int = 64                  # per-head non-RoPE q/k dim
    d_v: int = 64                     # per-head value dim
    rope_theta: float = 10000.0

    # ---- FFN / DeepSeekMoE ---------------------------------------------------
    n_dense_layers: int = 1           # first k layers use a dense SwiGLU FFN (DeepSeek "first_k_dense")
    dense_intermediate_dim: int = 1536
    n_shared_experts: int = 2
    n_routed_experts: int = 16
    top_k: int = 4
    expert_intermediate_dim: int = 384
    routed_scaling_factor: float = 1.0  # V3 uses 2.5 for 8-of-256; 1.0 is appropriate for 4-of-16

    # ---- Load balancing -------------------------------------------------------
    bias_update_speed: float = 1e-3   # gamma; annealed to 0 over the final `bias_anneal_frac` of training
    bias_anneal_frac: float = 0.15
    seq_aux_alpha: float = 1e-4       # V3's tiny complementary sequence-wise balance loss (aux_free mode)
    aux_loss_alpha: float = 1e-2      # classic Switch/GShard-style aux loss (aux_loss ablation mode)

    # ---- Multi-Token Prediction ------------------------------------------------
    mtp_depth: int = 1
    mtp_lambda_start: float = 0.3
    mtp_lambda_end: float = 0.1

    # ---- Ablation switches -----------------------------------------------------
    ffn_type: str = "moe"             # "moe" | "dense" (dense = iso-active baseline, see below)
    balance_mode: str = "aux_free"    # "aux_free" | "aux_loss"
    use_mtp: bool = True

    # ---- Performance switches ------------------------------------------------------------
    # None of these change the math or the checkpoint layout (verified in tests/test_perf.py).
    # Defaults locked from bench/bench_perf.py on Kaggle T4 (fp16, micro_bs 12, seq 1024):
    #   bmm +11.2% train | dense decode +84-97% generation | compile_regions +8.8% (TrainConfig.compile)
    #   fused CE -3.1% & +0.6 GiB (T4 is bandwidth-bound) | attn_pad_v -2.5% (mem-efficient SDPA already
    #   accepts v=64 on SM75)  -> both kept as tested options, off by default.
    moe_impl: str = "bmm"               # "loop" (one matmul set per expert) | "bmm" (padded batched matmul)
    moe_pad_limit: float = 2.0          # bmm -> loop fallback when padded slots > limit * real slots (skew guard)
    moe_dense_decode_tokens: int = 256  # no-grad calls with <= this many tokens run all experts densely (0 = off)
    loss_impl: str = "chunked"          # "chunked" (checkpointed chunks) | "fused" (linear+CE, no recompute)
    loss_chunk_tokens: int = 4096
    attn_pad_v: bool = False            # zero-pad V to the q/k head dim (only useful if SDPA falls back to math)

    def __post_init__(self) -> None:
        assert self.ffn_type in ("moe", "dense"), self.ffn_type
        assert self.balance_mode in ("aux_free", "aux_loss"), self.balance_mode
        assert self.moe_impl in ("loop", "bmm"), self.moe_impl
        assert self.loss_impl in ("fused", "chunked"), self.loss_impl
        assert self.moe_pad_limit >= 1.0
        assert self.d_rope % 2 == 0, "RoPE dim must be even"
        assert 0 < self.top_k <= self.n_routed_experts
        assert 0 <= self.n_dense_layers <= self.n_layers
        assert self.vocab_size <= 65536, "uint16 memmaps require vocab_size <= 65536"

    # ---- derived ----------------------------------------------------------------
    @property
    def qk_head_dim(self) -> int:
        return self.d_nope + self.d_rope

    @property
    def attn_scale(self) -> float:
        return self.qk_head_dim ** -0.5

    @property
    def iso_active_dense_dim(self) -> int:
        """Dense FFN width that matches the per-token FLOPs of shared + top_k routed experts."""
        return (self.n_shared_experts + self.top_k) * self.expert_intermediate_dim

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.ffn_type == "moe" and layer_idx >= self.n_dense_layers

    def ffn_dim_for_layer(self, layer_idx: int) -> int:
        """Intermediate dim of the dense FFN used at `layer_idx` (only meaningful for non-MoE layers)."""
        if layer_idx < self.n_dense_layers:
            return self.dense_intermediate_dim
        return self.iso_active_dense_dim

    # ---- (de)serialisation for self-contained checkpoints ---------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    # ---- presets -----------------------------------------------------------------
    @classmethod
    def tiny(cls, **overrides) -> "ModelConfig":
        """Small config for fast CPU unit tests (same structure, smaller widths)."""
        base = dict(vocab_size=512, d_model=128, n_layers=3, n_heads=4, max_seq_len=256,
                    d_c=32, d_c_prime=64, d_rope=16, d_nope=32, d_v=32,
                    dense_intermediate_dim=256, n_routed_experts=8, top_k=2,
                    expert_intermediate_dim=64)
        base.update(overrides)
        return cls(**base)


# =============================================================================
# Analytic parameter counter
# =============================================================================
def mla_param_count(cfg: ModelConfig) -> int:
    """Parameters of one MLA block (must match model.mla.MultiHeadLatentAttention exactly)."""
    H, d = cfg.n_heads, cfg.d_model
    return (
        d * cfg.d_c_prime                       # W^DQ
        + cfg.d_c_prime                         # q latent RMSNorm
        + cfg.d_c_prime * H * cfg.d_nope        # W^UQ
        + cfg.d_c_prime * H * cfg.d_rope        # W^QR
        + d * cfg.d_c                           # W^DKV
        + cfg.d_c                               # kv latent RMSNorm
        + d * cfg.d_rope                        # W^KR
        + cfg.d_c * H * cfg.d_nope              # W^UK
        + cfg.d_c * H * cfg.d_v                 # W^UV
        + H * cfg.d_v * d                       # W^O
    )


def swiglu_param_count(d_model: int, inter: int) -> int:
    return 3 * d_model * inter                  # gate, up, down (no biases)


def count_parameters(cfg: ModelConfig) -> Dict[str, int]:
    """
    Returns a breakdown of total and active parameters.

    * 'total'           : everything stored in the inference model (MTP excluded; it is stripped)
    * 'total_with_mtp'  : what is stored during pretraining
    * 'active'          : parameters touched per token at inference (embedding counted once, it is tied)
    * 'active_non_embed': active minus the (tied) embedding matrix
    The router's `expert_bias` is a buffer, not a parameter, so it is not counted.
    """
    d = cfg.d_model
    embed = cfg.vocab_size * d
    lm_head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    attn = mla_param_count(cfg)
    norms_per_layer = 2 * d                     # pre-attention + pre-FFN RMSNorm
    final_norm = d

    expert = swiglu_param_count(d, cfg.expert_intermediate_dim)
    router = cfg.n_routed_experts * d           # expert centroids e_i

    total_ffn = active_ffn = 0
    for i in range(cfg.n_layers):
        if cfg.is_moe_layer(i):
            total_ffn += (cfg.n_shared_experts + cfg.n_routed_experts) * expert + router
            active_ffn += (cfg.n_shared_experts + cfg.top_k) * expert + router
        else:
            p = swiglu_param_count(d, cfg.ffn_dim_for_layer(i))
            total_ffn += p
            active_ffn += p

    trunk_shared = embed + lm_head + cfg.n_layers * (attn + norms_per_layer) + final_norm
    total = trunk_shared + total_ffn
    active = trunk_shared + active_ffn

    mtp = 0
    if cfg.use_mtp:
        per_depth = (
            2 * d * d                           # M_k projection  [d, 2d]
            + 2 * d                             # RMSNorm(h) + RMSNorm(Emb)
            + attn + norms_per_layer            # one MLA block ...
            + swiglu_param_count(d, cfg.dense_intermediate_dim)  # ... with a dense SwiGLU FFN
            + d                                 # final norm before the shared lm_head
        )
        mtp = cfg.mtp_depth * per_depth

    return {
        "embedding": embed + lm_head,
        "attention_total": cfg.n_layers * attn,
        "attention_per_layer": attn,
        "ffn_total": total_ffn,
        "ffn_active": active_ffn,
        "mtp": mtp,
        "total": total,
        "total_with_mtp": total + mtp,
        "active": active,
        "active_non_embed": active - embed - lm_head,
    }


def format_param_report(cfg: ModelConfig) -> str:
    c = count_parameters(cfg)
    m = lambda n: f"{n / 1e6:8.2f}M"  # noqa: E731
    lines = [
        f"  embedding (tied)      {m(c['embedding'])}",
        f"  attention (MLA x{cfg.n_layers})    {m(c['attention_total'])}   ({c['attention_per_layer']:,} / layer)",
        f"  FFN total / active    {m(c['ffn_total'])} / {m(c['ffn_active'])}",
        f"  MTP (stripped later)  {m(c['mtp'])}",
        f"  TOTAL (inference)     {m(c['total'])}",
        f"  TOTAL (with MTP)      {m(c['total_with_mtp'])}",
        f"  ACTIVE / token        {m(c['active'])}   (non-embedding {m(c['active_non_embed'])})",
    ]
    return "\n".join(lines)


# =============================================================================
# Precision policy (bf16 on Ampere+, fp16 + GradScaler on Turing T4)
# =============================================================================
@dataclass
class PrecisionPolicy:
    name: str                          # "bf16" | "fp16" | "fp32"
    amp_dtype: Optional[torch.dtype]   # None -> run in fp32, no autocast
    use_grad_scaler: bool
    device_type: str                   # "cuda" | "cpu"

    def autocast(self):
        """Context manager for the forward pass."""
        if self.amp_dtype is None:
            return torch.autocast(self.device_type, enabled=False)
        return torch.autocast(self.device_type, dtype=self.amp_dtype)


def native_bf16_supported(device: Optional[torch.device] = None) -> bool:
    """
    True only for *hardware* bf16 (compute capability >= 8.0: A100, L4, A10, H100 ...).

    NOTE: `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`
    and therefore returns True on a T4 (SM75), where bf16 runs through slow emulation
    paths. We check the compute capability instead.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8


def resolve_precision(requested: str = "auto",
                      device: Optional[torch.device] = None,
                      enable_tf32: bool = True) -> PrecisionPolicy:
    """
    requested: "auto" | "bf16" | "fp16" | "fp32".
      auto -> bf16 (no scaler) on SM80+, fp16 + GradScaler on SM75 (T4), fp32 on CPU.
    """
    requested = requested.lower()
    if not torch.cuda.is_available():
        # CPU: fp32 by default (bf16 autocast works on CPU but is only useful for tests)
        if requested == "bf16":
            return PrecisionPolicy("bf16", torch.bfloat16, False, "cpu")
        return PrecisionPolicy("fp32", None, False, "cpu")

    if enable_tf32 and native_bf16_supported(device):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if requested == "auto":
        requested = "bf16" if native_bf16_supported(device) else "fp16"
    if requested == "bf16":
        if not native_bf16_supported(device):
            raise RuntimeError("bf16 requested but this GPU has no native bf16 (T4/SM75). Use fp16.")
        return PrecisionPolicy("bf16", torch.bfloat16, False, "cuda")
    if requested == "fp16":
        return PrecisionPolicy("fp16", torch.float16, True, "cuda")
    if requested == "fp32":
        return PrecisionPolicy("fp32", None, False, "cuda")
    raise ValueError(f"unknown precision '{requested}'")


# =============================================================================
# Environment detection & default paths
# =============================================================================
def detect_environment() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working"):
        return "kaggle"
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    return "local"


def default_ckpt_dir(run_name: str = "mini-deepseek") -> str:
    env = detect_environment()
    if env == "kaggle":
        return "/kaggle/working/checkpoints"
    if env == "colab":
        drive = "/content/drive/MyDrive"
        root = drive if os.path.isdir(drive) else "/content"
        return os.path.join(root, run_name, "checkpoints")
    return os.path.join(".", "checkpoints")


# =============================================================================
# Training configs
# =============================================================================
# Every field is a CLI flag of the matching train_*.py script (utils/runtime.py builds the parser):
#   --lr 3e-4   --compile / --no-compile   --betas 0.9,0.95   --model ffn_type=dense,use_mtp=False
@dataclass
class TrainConfig:
    run_name: str = "mini-deepseek"
    seed: int = 1337
    precision: str = "auto"                 # auto | bf16 | fp16 | fp32
    compile: bool = True                    # DeepSeekV3Mini.compile_regions(): +8.8% on T4, ~30 s warm-up
    deterministic: bool = False             # torch.use_deterministic_algorithms (slower; strict GPU reproducibility)

    # model
    model_preset: str = "base"              # base (~92M) | tiny (CPU tests)
    model: str = ""                         # comma-separated ModelConfig overrides, e.g. "ffn_type=dense,use_mtp=False"
    init_from: Optional[str] = None         # SFT/GRPO: checkpoint path, or "hf:<run_name>" to fetch from --hf_repo

    # data
    data_dir: str = "./data"
    seq_len: int = 1024
    micro_batch_size: int = 12              # per GPU; T4 fp16 seq 1024: ~8-9 GiB peak (bench_perf)
    grad_accum_steps: int = 4

    # optimiser (AdamW default; Muon optional on 2-D hidden weights)
    optimizer: str = "adamw"                # adamw | muon
    lr: float = 1.5e-3
    min_lr_ratio: float = 0.1               # final LR = lr * min_lr_ratio after the decay phase
    weight_decay: float = 0.1               # not applied to norms, embeddings, router centroids
    betas: tuple = (0.9, 0.95)
    adam_eps: float = 1e-8
    grad_clip: float = 1.0

    # WSD schedule (Warmup -> Stable -> Decay), defined over optimizer steps
    total_steps: int = 20_000
    warmup_steps: int = 500
    decay_frac: float = 0.15                # final 15% decays (aligns with expert-bias annealing)
    decay_shape: str = "1-sqrt"             # "1-sqrt" | "linear" | "cosine"

    # logging / eval
    log_every: int = 10
    eval_every: int = 500
    eval_batches: int = 50
    wandb_project: Optional[str] = "mini-deepseek-v3"
    wandb_mode: str = "auto"                # auto (online if WANDB_API_KEY set, else disabled) | online | offline | disabled

    # checkpointing (self-contained .pt; local rotation + optional HF Hub sync)
    ckpt_dir: str = field(default_factory=default_ckpt_dir)
    ckpt_every: int = 500
    keep_last: int = 2
    resume: bool = False                    # resume from <ckpt_dir>/<run_name>/ckpt_latest.pt
    hf_repo: Optional[str] = None           # e.g. "username/mini-deepseek-ckpts" (private); uses $HF_TOKEN
    resume_from_hf: bool = False            # download <run_name>/ckpt_latest.pt from hf_repo, then resume
    time_budget_hours: float = -1.0         # save + exit cleanly after this long; -1 = auto (11.3 h on Kaggle)
    stop_after_steps: int = -1              # debug/tests: stop (with checkpoint) after N steps this session

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PretrainConfig(TrainConfig):
    run_name: str = "pretrain"
    # tokens/step = world * micro_bs * accum * seq_len = 2 * 12 * 10 * 1024 = 245,760 -> ~10.2k steps for 2.5B
    total_tokens: float = 2.5e9             # total_steps is derived from this (overrides total_steps)
    grad_accum_steps: int = 10
    ckpt_every: int = 250                   # ~35 min on T4 x2
    eval_every: int = 250
    eval_batches: int = 20                  # per validation source
    mtp_switch_frac: float = 0.68           # MTP lambda 0.3 -> 0.1 after this fraction (V3: 10T of 14.8T)


@dataclass
class SFTConfig(TrainConfig):
    run_name: str = "sft"
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    total_steps: int = 3_000
    warmup_steps: int = 100
    decay_frac: float = 0.2
    micro_batch_size: int = 16
    grad_accum_steps: int = 4               # 2 GPUs x 16 x 4 = 128 examples / step
    weight_decay: float = 0.0
    ckpt_every: int = 500
    eval_every: int = 500
    eval_batches: int = 20
    gen_eval_problems: int = 100            # per eval set, greedy accuracy during/after SFT
    gen_max_new_tokens: int = 384


@dataclass
class GRPOConfig(TrainConfig):
    run_name: str = "grpo"
    compile: bool = False                   # variable-length rollouts would recompile constantly
    lr: float = 5e-6
    min_lr_ratio: float = 1.0
    weight_decay: float = 0.0
    total_steps: int = 500                  # rollout steps (each = ppo_epochs optimizer steps)
    warmup_steps: int = 10
    decay_frac: float = 0.0                 # constant LR after warmup
    ckpt_every: int = 25
    eval_every: int = 50
    # rollouts
    group_size: int = 8                     # G completions per prompt
    prompts_per_step: int = 32              # global (split across ranks; whole groups stay on one rank)
    max_prompt_len: int = 256
    max_new_tokens: int = 512               # prompt + completion <= ModelConfig.max_seq_len (1024)
    temperature: float = 1.0
    top_p: float = 1.0
    grpo_micro_batch: int = 8               # sequences per fwd/bwd chunk (memory)
    # objective (Dr. GRPO + DAPO)
    ppo_epochs: int = 2                     # mu > 1 so the clipped ratio is not identically 1
    eps_low: float = 0.2
    eps_high: float = 0.28                  # DAPO clip-higher
    beta_kl: float = 0.0                    # k3 KL to frozen reference; 0 disables (and skips the ref model)
    std_normalize: bool = False             # Dr. GRPO: False removes difficulty bias; flag kept for ablation
    loss_agg: str = "token"                 # "token" (DAPO/Dr.GRPO) | "seq_mean" (original GRPO)
    dynamic_sampling: bool = True           # DAPO: drop zero-variance groups, refill
    max_resample_rounds: int = 3            # extra rollout rounds to refill dropped groups
    mask_truncated: bool = True             # DAPO overlong filtering: no gradient from cut-off completions
    logprob_clamp: float = 20.0
    # rewards
    reward_correct: float = 1.0
    reward_format_only: float = 0.1
    reward_none: float = 0.0
    # tasks
    task_mix: str = "countdown:0.5,arith:0.5"
    curriculum: bool = True                 # sample difficulty levels with reward variance p(1-p) near max
    eval_problems: int = 100                # per eval set (greedy) at each eval; full GSM8K at the end
