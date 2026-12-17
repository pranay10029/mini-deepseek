"""
tests/test_mla.py — Step 1 verification for config.py + model/mla.py

Run either way (from the repo root):
    python tests/test_mla.py          # standalone runner with a printed report
    python -m pytest tests/test_mla.py -q

What is verified
----------------
 1. Parameter counts: MLA module == analytic counter; full model lands in 85-115M total / 35-45M active;
    the dense iso-active baseline matches MoE active params (ablation row 1 is FLOP-fair)
 2. Shapes + compressed-cache footprint (latent cache vs. standard MHA cache)
 3. Causality (future tokens never influence the past)
 4. KV-cache equivalence in FP32: full forward == prefill + chunked prefill + token-by-token decode
 5. The SDPA `is_causal` top-left trap is real, and our masking avoids it
 6. Absorbed vs unabsorbed equivalence (full sequence and cached decode)
 7. Left-padded batched decoding == per-sample unpadded decoding (needed for GRPO rollouts)
 8. RoPE relative-position invariance (shifting all positions leaves outputs unchanged)
 9. SDPA path == eager fp32-softmax reference
10. Gradients reach every parameter; absorbed mode refuses to train
11. Low precision (FP16 on T4 via autocast and pure-half weights, BF16 where native / on CPU):
    error vs FP32 reference, cached-vs-full, absorbed-vs-unabsorbed, finiteness under sharp attention
12. Precision policy picks fp16+GradScaler on SM75 (T4) and bf16 on SM80+

Exact bit-equality between the cached and full paths is NOT asserted: they use different kernels and
reduction orders, so equality only holds up to floating-point tolerance. Tolerances are printed.
"""

from __future__ import annotations

import os
import sys
import time
import traceback

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import (ModelConfig, count_parameters, format_param_report,  # noqa: E402
                    mla_param_count, native_bf16_supported, resolve_precision)
from model.mla import (MLAKVCache, MultiHeadLatentAttention, build_attention_mask,  # noqa: E402
                       cache_elems_per_token)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":                      # strict fp32 for the fp32 tests
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

FP32_TOL = 2e-5                                # relative L2 error (observed ~1e-7 on CPU)
LOW_PREC_TOL = {"fp16": 5e-3, "bf16": 3e-2}    # relative L2 error vs fp32 reference / between paths

_METRICS: list = []


def _log(name: str, value: float, tol: float) -> None:
    _METRICS.append((name, value, tol))


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def make_mla(cfg: ModelConfig = None, seed: int = 0, **kw) -> MultiHeadLatentAttention:
    torch.manual_seed(seed)
    cfg = cfg or ModelConfig()
    return MultiHeadLatentAttention(cfg, **kw).to(DEVICE).eval()


def make_input(B: int, T: int, d: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(B, T, d, generator=g).to(DEVICE)


@torch.no_grad()
def decode_incrementally(mla, x, prefill: int, chunk: int = 0, max_len: int = None):
    """prefill `prefill` tokens, then optionally one chunk of `chunk` tokens, then 1 token at a time."""
    B, T, _ = x.shape
    cache = MLAKVCache(max_len or T)
    outs = [mla(x[:, :prefill], cache=cache)]
    t = prefill
    if chunk:
        outs.append(mla(x[:, t:t + chunk], cache=cache))
        t += chunk
    while t < T:
        outs.append(mla(x[:, t:t + 1], cache=cache))
        t += 1
    return torch.cat(outs, dim=1), cache


# =============================================================================
# 1. Parameter counts
# =============================================================================
def test_parameter_counts():
    cfg = ModelConfig()
    mla = MultiHeadLatentAttention(cfg)
    n_mla = sum(p.numel() for p in mla.parameters())
    assert n_mla == mla_param_count(cfg) == 803_200, n_mla

    c = count_parameters(cfg)
    assert 85e6 <= c["total"] <= 115e6, c["total"]
    assert 85e6 <= c["total_with_mtp"] <= 115e6, c["total_with_mtp"]
    assert 35e6 <= c["active"] <= 45e6, c["active"]

    dense = count_parameters(ModelConfig(ffn_type="dense"))
    assert dense["total"] == dense["active"]
    rel = abs(dense["active"] - c["active"]) / c["active"]
    assert rel < 0.01, f"dense baseline not iso-active: {rel:.3%}"
    _log("iso-active mismatch dense vs MoE (rel)", rel, 0.01)


# =============================================================================
# 2. Shapes + cache footprint
# =============================================================================
@torch.no_grad()
def test_shapes_and_cache_footprint():
    cfg = ModelConfig()
    mla = make_mla(cfg)
    B, T = 3, 17
    x = make_input(B, T, cfg.d_model)
    y = mla(x)
    assert y.shape == (B, T, cfg.d_model)

    cache = MLAKVCache(max_len=32)
    y2 = mla(x, cache=cache)
    assert y2.shape == (B, T, cfg.d_model)
    assert cache.length == T
    assert cache.c_kv.shape == (B, 32, cfg.d_c)
    assert cache.k_rope.shape == (B, 32, cfg.d_rope)

    mla_e, mha_e = cache_elems_per_token(cfg)
    assert (mla_e, mha_e) == (160, 1280)
    _log("cache elems/token/layer MLA vs MHA (ratio)", mha_e / mla_e, 8.0)


# =============================================================================
# 3. Causality
# =============================================================================
@torch.no_grad()
def test_causality():
    cfg = ModelConfig()
    mla = make_mla(cfg)
    x = make_input(2, 32, cfg.d_model)
    x2 = x.clone()
    x2[:, 20:] += 5.0 * torch.randn_like(x2[:, 20:])
    y, y2 = mla(x), mla(x2)
    assert torch.allclose(y[:, :20], y2[:, :20], atol=1e-6, rtol=0)
    assert not torch.allclose(y[:, 20:], y2[:, 20:], atol=1e-3)


# =============================================================================
# 4. KV-cache equivalence (FP32)
# =============================================================================
@torch.no_grad()
def test_kv_cache_equivalence_fp32():
    cfg = ModelConfig()
    for absorbed in (False, True):
        mla = make_mla(cfg)
        if absorbed:
            mla.absorb()
        x = make_input(2, 48, cfg.d_model)
        full = mla(x)
        inc, cache = decode_incrementally(mla, x, prefill=16, chunk=8)   # 16 + 8 chunk + 24 singles
        assert cache.length == 48
        e = rel_err(inc, full)
        tag = "absorbed" if absorbed else "unabsorbed"
        _log(f"fp32 cached-vs-full ({tag})", e, FP32_TOL)
        assert e < FP32_TOL, (tag, e)


# =============================================================================
# 5. The is_causal top-left trap
# =============================================================================
@torch.no_grad()
def test_is_causal_trap_is_real_and_avoided():
    """
    SDPA(is_causal=True) with q_len < kv_len masks with the TOP-LEFT diagonal:
    a chunk of queries at positions 16..23 would only see keys 0..7. Demonstrate that this
    produces a different answer, and that our explicit offset mask gives the correct one.
    """
    import torch.nn.functional as F
    torch.manual_seed(0)
    B, H, past, T, D = 1, 2, 16, 8, 16
    q = torch.randn(B, H, T, D, device=DEVICE)
    k = torch.randn(B, H, past + T, D, device=DEVICE)
    v = torch.randn(B, H, past + T, D, device=DEVICE)
    wrong = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    right = F.scaled_dot_product_attention(q, k, v, attn_mask=build_attention_mask(T, past, device=DEVICE))
    # brute-force reference: query i (absolute past+i) sees keys 0..past+i
    ref = torch.stack([
        F.scaled_dot_product_attention(q[:, :, i:i + 1], k[:, :, :past + i + 1], v[:, :, :past + i + 1])[:, :, 0]
        for i in range(T)], dim=2)
    assert rel_err(right, ref) < 1e-5
    assert rel_err(wrong, ref) > 1e-2, "trap not reproduced (PyTorch semantics changed?)"


# =============================================================================
# 6. Absorbed vs unabsorbed
# =============================================================================
@torch.no_grad()
def test_absorbed_matches_unabsorbed_fp32():
    cfg = ModelConfig()
    mla = make_mla(cfg)
    x = make_input(2, 40, cfg.d_model)
    ref = mla(x)
    mla.absorb()
    assert mla.w_q_absorbed.shape == (cfg.n_heads * cfg.d_c, cfg.d_c_prime)
    assert mla.w_o_absorbed.shape == (cfg.d_model, cfg.n_heads * cfg.d_c)
    out = mla(x)
    e = rel_err(out, ref)
    _log("fp32 absorbed-vs-unabsorbed (full seq)", e, FP32_TOL)
    assert e < FP32_TOL, e
    # absorbed buffers are not saved in state_dict
    assert "w_q_absorbed" not in mla.state_dict()
    mla.unabsorb()
    assert not mla.absorbed and "w_q_absorbed" not in dict(mla.named_buffers())
    assert rel_err(mla(x), ref) == 0.0


# =============================================================================
# 7. Left padding (batched GRPO rollouts)
# =============================================================================
@torch.no_grad()
def test_left_padded_batch_matches_unpadded():
    cfg = ModelConfig()
    for absorbed in (False, True):
        mla = make_mla(cfg)
        if absorbed:
            mla.absorb()
        lens = [12, 7]                            # prompt lengths; batch is left-padded to 12
        P, new = max(lens), 6                     # then decode 6 new tokens
        xs = [make_input(1, L + new, cfg.d_model, seed=10 + i) for i, L in enumerate(lens)]

        # reference: each sequence alone, no padding
        refs = []
        for x in xs:
            out, _ = decode_incrementally(mla, x, prefill=x.shape[1] - new)
            refs.append(out)

        # batched, left-padded
        B = len(lens)
        X = torch.zeros(B, P + new, cfg.d_model, device=DEVICE)
        valid = torch.zeros(B, P + new, dtype=torch.bool, device=DEVICE)
        pos = torch.zeros(B, P + new, dtype=torch.long, device=DEVICE)
        for b, (L, x) in enumerate(zip(lens, xs)):
            pad = P - L
            X[b, pad:] = x[0]
            valid[b, pad:] = True
            pos[b, pad:] = torch.arange(L + new, device=DEVICE)

        cache = MLAKVCache(P + new)
        outs = [mla(X[:, :P], position_ids=pos[:, :P], cache=cache,
                    attn_mask=build_attention_mask(P, 0, valid[:, :P]))]
        for t in range(P, P + new):
            outs.append(mla(X[:, t:t + 1], position_ids=pos[:, t:t + 1], cache=cache,
                            attn_mask=build_attention_mask(1, t, valid[:, :t + 1])))
        Y = torch.cat(outs, dim=1)
        assert torch.isfinite(Y).all()
        tag = "absorbed" if absorbed else "unabsorbed"
        for b, L in enumerate(lens):
            e = rel_err(Y[b, P - L:], refs[b][0])
            _log(f"fp32 left-pad batch vs single, seq{b} ({tag})", e, FP32_TOL)
            assert e < FP32_TOL, (tag, b, e)


# =============================================================================
# 8. RoPE relative-position invariance
# =============================================================================
@torch.no_grad()
def test_rope_shift_invariance():
    cfg = ModelConfig()
    mla = make_mla(cfg)
    B, T = 2, 24
    x = make_input(B, T, cfg.d_model)
    p0 = torch.arange(T, device=DEVICE).unsqueeze(0).expand(B, T)
    e = rel_err(mla(x, position_ids=p0 + 300), mla(x, position_ids=p0))
    _log("fp32 RoPE shift(+300) invariance", e, 1e-4)
    assert e < 1e-4, e


@torch.no_grad()
def test_rope_survives_half_cast():
    """model.to(fp16) must not round RoPE frequencies (frozen fp16 reference model in GRPO)."""
    cfg = ModelConfig()
    mla = make_mla(cfg)
    pos = torch.arange(1024, device=DEVICE).unsqueeze(0)
    cos32, sin32 = mla.rotary(pos)
    mla = mla.to(torch.float16)
    cos16, sin16 = mla.rotary(pos)
    assert cos16.dtype == torch.float32
    assert torch.equal(cos32, cos16) and torch.equal(sin32, sin16)


# =============================================================================
# 9. SDPA vs eager reference
# =============================================================================
@torch.no_grad()
def test_sdpa_matches_eager():
    cfg = ModelConfig()
    a = make_mla(cfg, attn_impl="sdpa")
    b = make_mla(cfg, attn_impl="eager")
    x = make_input(2, 33, cfg.d_model)
    e = rel_err(a(x), b(x))
    _log("fp32 SDPA vs eager-softmax", e, FP32_TOL)
    assert e < FP32_TOL, e


# =============================================================================
# 10. Gradients / training guard
# =============================================================================
def test_gradients_and_training_guard():
    cfg = ModelConfig()
    mla = make_mla(cfg).train()
    x = make_input(2, 16, cfg.d_model).requires_grad_(True)
    mla(x).pow(2).mean().backward()
    for n, p in mla.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert p.grad.abs().sum() > 0, f"zero grad for {n}"
    assert x.grad is not None and torch.isfinite(x.grad).all()

    mla.absorb()
    try:
        mla(x)
        raise AssertionError("absorbed MLA should refuse to run in training mode with grad")
    except RuntimeError:
        pass


# =============================================================================
# 11. Low precision
# =============================================================================
def _low_precision_modes():
    """(name, dtype, mode) where mode is 'autocast' (fp32 master weights) or 'pure' (half weights)."""
    modes = []
    if DEVICE.type == "cuda":
        modes += [("fp16", torch.float16, "autocast"), ("fp16", torch.float16, "pure")]
        if native_bf16_supported():
            modes += [("bf16", torch.bfloat16, "autocast"), ("bf16", torch.bfloat16, "pure")]
    else:
        modes += [("bf16", torch.bfloat16, "autocast"), ("bf16", torch.bfloat16, "pure")]
        try:
            with torch.autocast("cpu", dtype=torch.float16):
                torch.nn.functional.scaled_dot_product_attention(*[torch.randn(1, 1, 4, 8)] * 3)
            modes += [("fp16", torch.float16, "autocast")]
        except Exception:
            pass
    return modes


@torch.no_grad()
def test_low_precision():
    cfg = ModelConfig()
    modes = _low_precision_modes()
    assert modes, "no low-precision mode available"
    x32 = make_input(4, 64, cfg.d_model)
    for name, dtype, mode in modes:
        tol = LOW_PREC_TOL[name]
        ref_mla = make_mla(cfg)
        ref = ref_mla(x32)                                     # fp32 reference

        mla = make_mla(cfg)
        if mode == "pure":
            mla = mla.to(dtype)
            x, ctx = x32.to(dtype), torch.autocast(DEVICE.type, enabled=False)
        else:
            x, ctx = x32, torch.autocast(DEVICE.type, dtype=dtype)

        with ctx:
            full = mla(x)
            inc, _ = decode_incrementally(mla, x, prefill=24, chunk=8)
            mla.absorb()
            full_abs = mla(x)
            inc_abs, _ = decode_incrementally(mla, x, prefill=24, chunk=8)
            mla.unabsorb()
        tag = f"{name}/{mode}"
        for t in (full, inc, full_abs, inc_abs):
            assert torch.isfinite(t).all(), tag
        checks = {
            f"{tag} full vs fp32 ref": rel_err(full, ref),
            f"{tag} cached vs full": rel_err(inc, full),
            f"{tag} absorbed vs unabsorbed": rel_err(full_abs, full),
            f"{tag} absorbed-cached vs fp32 ref": rel_err(inc_abs, ref),
        }
        for k, v in checks.items():
            lim = 2 * tol if "absorbed" in k else tol
            _log(k, v, lim)
            assert v < lim, (k, v)

        # Stress: sharpen attention (simulates trained, peaky heads); must stay finite
        sharp = make_mla(cfg)
        with torch.no_grad():
            for w in (sharp.w_uq, sharp.w_uk, sharp.w_qr, sharp.w_kr):
                w.weight.mul_(6.0)
        if mode == "pure":
            sharp = sharp.to(dtype)
        with ctx:
            ys = sharp(x * 4)
        assert torch.isfinite(ys).all(), f"{tag}: non-finite under sharp attention"


# =============================================================================
# 12. Precision policy
# =============================================================================
def test_precision_policy():
    pol = resolve_precision("auto", enable_tf32=False)
    if DEVICE.type == "cpu":
        assert pol.name == "fp32" and not pol.use_grad_scaler
    elif native_bf16_supported():
        assert pol.name == "bf16" and not pol.use_grad_scaler
    else:                                   # T4 / SM75
        assert pol.name == "fp16" and pol.use_grad_scaler and pol.amp_dtype == torch.float16
        # torch.cuda.is_bf16_supported() would (wrongly, for our purposes) say True here via emulation
    _log(f"precision policy -> {pol.name} (scaler={pol.use_grad_scaler})", 0.0, 1.0)


# =============================================================================
# Optional CUDA benchmark: decode-step latency, absorbed vs unabsorbed (runner only)
# =============================================================================
@torch.no_grad()
def bench_decode(B: int = 64, ctx: int = 768, steps: int = 50) -> None:
    if DEVICE.type != "cuda":
        print("bench_decode: skipped (no CUDA)")
        return
    cfg = ModelConfig()
    pol = resolve_precision("auto", enable_tf32=False)
    print(f"bench_decode: B={B}, cached ctx={ctx}, {steps} steps, {pol.name}, single MLA layer")
    for absorbed in (False, True):
        mla = make_mla(cfg)
        if absorbed:
            mla.absorb()
        x = make_input(B, ctx + steps, cfg.d_model)
        cache = MLAKVCache(ctx + steps)
        with pol.autocast():
            mla(x[:, :ctx], cache=cache)
            torch.cuda.synchronize()
            t0 = time.time()
            for t in range(ctx, ctx + steps):
                mla(x[:, t:t + 1], cache=cache)
            torch.cuda.synchronize()
        ms = (time.time() - t0) / steps * 1e3
        tag = "absorbed  " if absorbed else "unabsorbed"
        print(f"  {tag}: {ms:7.3f} ms/step   cache={cache.nbytes() / 2**20:6.1f} MiB")


# =============================================================================
# Standalone runner
# =============================================================================
def _env_banner() -> str:
    lines = [f"torch {torch.__version__} | device: {DEVICE}"]
    if DEVICE.type == "cuda":
        for i in range(torch.cuda.device_count()):
            cap = torch.cuda.get_device_capability(i)
            lines.append(f"  GPU{i}: {torch.cuda.get_device_name(i)}  SM{cap[0]}{cap[1]}  "
                         f"native bf16={native_bf16_supported(torch.device('cuda', i))}")
    return "\n".join(lines)


if __name__ == "__main__":
    print("=" * 78)
    print(_env_banner())
    print("-" * 78)
    print("Parameter budget (ModelConfig defaults):")
    print(format_param_report(ModelConfig()))
    print("Dense iso-active baseline:")
    print(format_param_report(ModelConfig(ffn_type="dense", use_mtp=False)))
    print("=" * 78)

    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS  {name:<48s} {time.time() - t0:6.2f}s")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()

    print("-" * 78)
    print(f"{'metric':<52s} {'value':>11s} {'limit':>9s}")
    for n, v, tol in _METRICS:
        print(f"{n:<52s} {v:11.3e} {tol:9.1e}")
    print("=" * 78)
    bench_decode()
    print("=" * 78)
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
