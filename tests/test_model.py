"""
tests/test_model.py — Step 2 single-process verification (MoE, MTP, full model, generation).

    python tests/test_model.py           # standalone report + CUDA benchmarks (train step, generation)
    python -m pytest tests/test_model.py -q

DDP behaviour is covered separately by tests/test_ddp.py (needs torchrun, 2 processes).
"""

from __future__ import annotations

import gc
import math
import os
import sys
import time
import traceback

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ModelConfig, count_parameters, resolve_precision, native_bf16_supported  # noqa: E402
from model.deepseek import DeepSeekV3Mini  # noqa: E402
from model.mla import MLAKVCache  # noqa: E402
from model.moe import DeepSeekMoE, gamma_schedule  # noqa: E402
from model.mtp import filter_mtp_keys  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

_METRICS: list = []


def _log(name, value, limit):
    _METRICS.append((name, float(value), float(limit)))


def build(cfg=None, seed=0, mode="eval") -> DeepSeekV3Mini:
    torch.manual_seed(seed)
    m = DeepSeekV3Mini(cfg or ModelConfig()).to(DEVICE)
    return m.train() if mode == "train" else m.eval()


def rand_ids(B, T, V, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (B, T), generator=g).to(DEVICE)


# =============================================================================
# Parameter counts
# =============================================================================
def test_param_counts_all_variants():
    variants = {
        "moe+mtp (default)": ModelConfig(),
        "moe, no mtp": ModelConfig(use_mtp=False),
        "moe aux_loss": ModelConfig(balance_mode="aux_loss"),
        "dense iso-active": ModelConfig(ffn_type="dense"),
    }
    for name, cfg in variants.items():
        m = DeepSeekV3Mini(cfg)
        expected = count_parameters(cfg)["total_with_mtp"]
        assert m.num_parameters() == expected, (name, m.num_parameters(), expected)
    m = DeepSeekV3Mini(ModelConfig())
    removed = m.strip_mtp()
    c = count_parameters(ModelConfig())
    assert removed == c["mtp"] and m.num_parameters() == c["total"]
    # expert_bias is a checkpointed buffer, not a parameter
    sd = m.state_dict()
    assert sum(k.endswith("router.expert_bias") for k in sd) == 7
    assert not any(n.endswith("expert_bias") for n, _ in m.named_parameters())


# =============================================================================
# Init sanity
# =============================================================================
def test_init_loss_near_log_vocab():
    cfg = ModelConfig()
    m = build(cfg, mode="train")
    ids = rand_ids(2, 129, cfg.vocab_size)
    with torch.no_grad():
        o = m(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=0.3)
    ln_v = math.log(cfg.vocab_size)
    for k in ("main_loss", "mtp_loss"):
        _log(f"init {k} - ln(V)", abs(o[k].item() - ln_v), 0.3)
        assert abs(o[k].item() - ln_v) < 0.3, (k, o[k].item())


# =============================================================================
# Router math
# =============================================================================
@torch.no_grad()
def test_router_selection_uses_bias_but_gates_do_not():
    cfg = ModelConfig()
    moe = DeepSeekMoE(cfg).to(DEVICE).eval()
    x = torch.randn(1, 32, cfg.d_model, device=DEVICE)
    moe.router.expert_bias[5] = 10.0                     # force expert 5 into every top-k
    idx, gates, scores = moe.router(x)
    assert (idx == 5).any(dim=-1).all()
    sel = scores.gather(-1, idx)
    torch.testing.assert_close(gates, sel / sel.sum(-1, keepdim=True))   # unbiased, normalised
    torch.testing.assert_close(gates.sum(-1), torch.ones_like(gates[..., 0]))
    assert scores.dtype == torch.float32 and gates.dtype == torch.float32


def test_unused_expert_still_gets_zero_grad():
    """DDP safety: an expert with zero tokens must still receive a (zero) gradient, not None."""
    cfg = ModelConfig()
    moe = DeepSeekMoE(cfg).to(DEVICE).train()
    with torch.no_grad():
        moe.router.expert_bias[3] = -1e4                 # expert 3 never selected
    for impl in ("loop", "bmm"):
        moe.cfg = ModelConfig(moe_impl=impl, moe_pad_limit=100.0)
        moe.zero_grad(set_to_none=True)
        y, aux = moe(torch.randn(2, 16, cfg.d_model, device=DEVICE))
        (y.pow(2).mean() + aux).backward()
        assert moe.last_impl == impl
        for w in (moe.w13, moe.w2):
            assert w.grad is not None
            assert w.grad[3].abs().sum() == 0, impl
            assert w.grad.abs().sum() > 0, impl


def test_moe_is_deterministic():
    cfg = ModelConfig()
    moe = DeepSeekMoE(cfg).to(DEVICE).train()
    x = torch.randn(4, 64, cfg.d_model, device=DEVICE)
    grads = []
    for _ in range(2):
        moe.zero_grad(set_to_none=True)
        y, aux = moe(x)
        (y.float().pow(2).mean() + aux).backward()
        grads.append(torch.cat([p.grad.flatten() for p in moe.parameters()]))
    assert torch.equal(grads[0], grads[1]), "MoE forward/backward is not bitwise deterministic"


# =============================================================================
# Bias updates
# =============================================================================
@torch.no_grad()
def test_bias_update_sign_rule():
    cfg = ModelConfig()
    m = build(cfg)
    r = m.routers()[0]
    counts = torch.tensor([10.0, 30.0, 20.0, 20.0] * 4, device=DEVICE)   # mean 20
    r.apply_bias_update(counts, gamma=1e-3)
    expected = torch.tensor([1e-3, -1e-3, 0.0, 0.0] * 4, device=DEVICE)
    torch.testing.assert_close(r.expert_bias, expected)


def test_gamma_schedule():
    T = 1000
    assert gamma_schedule(0, T) == 1e-3
    assert gamma_schedule(849, T) == 1e-3
    assert 0 < gamma_schedule(900, T) < 1e-3
    assert gamma_schedule(1000, T) == 0.0
    assert gamma_schedule(5000, T) == 0.0


@torch.no_grad()
def test_counts_only_tracked_in_training():
    cfg = ModelConfig()
    m = build(cfg, mode="eval")
    ids = rand_ids(2, 32, cfg.vocab_size)
    m(ids)
    assert m.routers()[0].token_counts.sum() == 0
    m.train()
    m(ids)
    assert m.routers()[0].token_counts.sum() == 2 * 32 * cfg.top_k
    m.set_router_tracking(False)
    m(ids)
    assert m.routers()[0].token_counts.sum() == 0


@torch.no_grad()
def test_bias_update_balances_skewed_router():
    """
    Inputs share a consistent direction d (as real residual streams do) and experts 0-3 are
    aligned with it, so they win most top-k slots. With the real gamma = 1e-3, aux-free bias
    updates alone must bring MaxVio down to near the sampling-noise floor.
    """
    torch.manual_seed(0)
    cfg = ModelConfig()
    moe = DeepSeekMoE(cfg).to(DEVICE).train()
    r = moe.router
    d = torch.randn(cfg.d_model, device=DEVICE)
    d /= d.norm()
    r.centroids[:4] += 0.3 * d
    history = []
    for _ in range(400):
        r(torch.randn(1, 1024, cfg.d_model, device=DEVICE) + 2.0 * d)   # 1024 tokens / step
        c = r.token_counts.clone()
        history.append(((c.max() - c.mean()) / c.mean()).item())
        r.apply_bias_update(c, gamma=1e-3)
        r.reset_counts()
    first, last = sum(history[:5]) / 5, sum(history[-50:]) / 50
    _log("bias balancing (gamma=1e-3): MaxVio first 5 steps", first, float("inf"))
    _log("bias balancing (gamma=1e-3): MaxVio last 50 steps", last, 0.2)
    assert first > 1.2, first
    assert last < 0.2, (first, last)
    assert (r.expert_bias[:4] < 0).all() and (r.expert_bias[4:] > 0).all()


def test_aux_loss_modes():
    ids = rand_ids(2, 64, 16384)
    # aux-free: tiny sequence-wise loss, with gradient to the centroids
    m = build(ModelConfig(), mode="train")
    o = m(ids[:, :-1], labels=ids[:, 1:])
    n_moe = len(m.routers())
    assert 0 < o["aux_loss"].item() < 3 * n_moe * 1e-4, o["aux_loss"].item()
    o["aux_loss"].backward()
    assert m.routers()[0].centroids.grad.abs().sum() > 0
    # aux-loss mode: larger batch-level loss, bias never moves
    m2 = build(ModelConfig(balance_mode="aux_loss"), mode="train")
    o2 = m2(ids[:, :-1], labels=ids[:, 1:])
    assert 0.5 * n_moe * 1e-2 < o2["aux_loss"].item() < 3 * n_moe * 1e-2
    m2.update_router_biases(gamma=1e-3)
    assert all(r.expert_bias.abs().sum() == 0 for r in m2.routers())


# =============================================================================
# Causality
# =============================================================================
@torch.no_grad()
def test_causality_main_and_mtp():
    cfg = ModelConfig()
    m = build(cfg)
    ids = rand_ids(1, 48, cfg.vocab_size)
    ids2 = ids.clone()
    ids2[:, 30:] = (ids2[:, 30:] + 7) % cfg.vocab_size
    h1, _ = m.trunk(ids)
    h2, _ = m.trunk(ids2)
    assert torch.allclose(h1[:, :30], h2[:, :30], atol=1e-5)
    # MTP at position t sees h_t and Emb(x_{t+1}); changing x_30.. may only affect t >= 29
    mtp1 = m.mtp_hiddens(h1, ids)[0]
    mtp2 = m.mtp_hiddens(h2, ids2)[0]
    assert torch.allclose(mtp1[:, :29], mtp2[:, :29], atol=1e-5)
    assert not torch.allclose(mtp1[:, 29], mtp2[:, 29], atol=1e-4)


# =============================================================================
# strip_mtp + loading a pretraining checkpoint
# =============================================================================
@torch.no_grad()
def test_strip_mtp_and_load_pretrained():
    cfg = ModelConfig()
    pre = build(cfg)
    ids = rand_ids(2, 32, cfg.vocab_size)
    ref = pre(ids, return_logits=True)["logits"]
    sd = {"module." + k: v for k, v in pre.state_dict().items()}        # as saved from a DDP model
    child = DeepSeekV3Mini(ModelConfig(use_mtp=False)).to(DEVICE).eval()
    child.load_state_dict(filter_mtp_keys(sd), strict=True)
    assert torch.equal(child(ids, return_logits=True)["logits"], ref)
    pre.strip_mtp()
    assert pre.mtp is None and not pre.cfg.use_mtp
    assert torch.equal(pre(ids, return_logits=True)["logits"], ref)


# =============================================================================
# Generation
# =============================================================================
@torch.no_grad()
def naive_greedy(m, ids, n):
    for _ in range(n):
        nxt = m(ids, return_logits=True, last_only=True)["logits"][:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return ids


@torch.no_grad()
def test_generate_matches_naive_greedy_fp32():
    cfg = ModelConfig()
    m = build(cfg)
    m.strip_mtp()
    prompt = rand_ids(3, 12, cfg.vocab_size)
    ref = naive_greedy(m, prompt, 20)
    for absorb in (False, True):
        out = m.generate(prompt, max_new_tokens=20, temperature=0.0, absorb=absorb)
        assert torch.equal(out, ref), f"cached greedy != naive greedy (absorb={absorb})"
    assert all(not blk.attn.absorbed for blk in m.layers), "generate() must restore unabsorbed weights"


@torch.no_grad()
def test_generate_left_padded_batch():
    cfg = ModelConfig()
    m = build(cfg)
    m.strip_mtp()
    lens, P, N = [10, 6, 3], 10, 12
    prompts = [rand_ids(1, L, cfg.vocab_size, seed=20 + i) for i, L in enumerate(lens)]
    singles = [m.generate(p, max_new_tokens=N, temperature=0.0)[0, p.shape[1]:] for p in prompts]
    batch = torch.zeros(len(lens), P, dtype=torch.long, device=DEVICE)
    mask = torch.zeros(len(lens), P, dtype=torch.bool, device=DEVICE)
    for b, p in enumerate(prompts):
        batch[b, P - p.shape[1]:] = p[0]
        mask[b, P - p.shape[1]:] = True
    for absorb in (False, True):
        out = m.generate(batch, attention_mask=mask, max_new_tokens=N, temperature=0.0, absorb=absorb)
        for b in range(len(lens)):
            assert torch.equal(out[b, P:], singles[b]), (absorb, b)


@torch.no_grad()
def test_generate_eos_and_sampling():
    cfg = ModelConfig()
    m = build(cfg)
    m.strip_mtp()
    prompt = rand_ids(4, 8, cfg.vocab_size)
    g = torch.Generator(device=DEVICE).manual_seed(0)
    out = m.generate(prompt, max_new_tokens=16, temperature=1.0, top_p=0.9, generator=g)
    assert out.shape == (4, 24) and out.min() >= 0 and out.max() < cfg.vocab_size
    # make the first generated token the EOS for every row -> stops after one step
    first = m.generate(prompt, max_new_tokens=1, temperature=0.0)[:, -1]
    if bool((first == first[0]).all()):
        out = m.generate(prompt, max_new_tokens=16, temperature=0.0, eos_token_id=int(first[0]))
        assert out.shape[1] == 9


@torch.no_grad()
def test_low_precision_cached_logits():
    """Teacher-forced: cached incremental logits vs full-sequence logits in fp16/bf16."""
    cfg = ModelConfig()
    modes = [("fp16", torch.float16)] if DEVICE.type == "cuda" else [("bf16", torch.bfloat16)]
    if DEVICE.type == "cuda" and native_bf16_supported():
        modes.append(("bf16", torch.bfloat16))
    m = build(cfg)
    m.strip_mtp()
    ids = rand_ids(4, 96, cfg.vocab_size)
    ref32 = m(ids, return_logits=True)["logits"]
    for name, dt in modes:
        with torch.autocast(DEVICE.type, dtype=dt):
            full = m(ids, return_logits=True)["logits"]
            for absorb in (False, True):
                if absorb:
                    m.absorb_attention()
                caches = [MLAKVCache(96) for _ in m.layers]
                parts = [m(ids[:, :32], caches=caches, return_logits=True)["logits"]]
                for t in range(32, 96):
                    parts.append(m(ids[:, t:t + 1], caches=caches, return_logits=True)["logits"])
                inc = torch.cat(parts, dim=1)
                m.unabsorb_attention()
                assert torch.isfinite(inc).all()
                agree = (inc.argmax(-1) == full.argmax(-1)).float().mean().item()
                agree32 = (inc.argmax(-1) == ref32.argmax(-1)).float().mean().item()
                rel = ((inc - full).norm() / full.norm()).item()
                tag = f"{name} {'absorbed' if absorb else 'unabsorbed'}"
                _log(f"{tag}: cached-vs-full argmax agreement", agree, 0.97)
                _log(f"{tag}: cached-vs-fp32 argmax agreement", agree32, 0.95)
                rel_lim = 0.02 if name == "fp16" else 0.06       # bf16 has a 8-bit mantissa
                _log(f"{tag}: cached-vs-full logits rel err", rel, rel_lim)
                assert agree >= 0.97 and agree32 >= 0.95 and rel < rel_lim, (tag, agree, agree32, rel)


# =============================================================================
# Learning sanity
# =============================================================================
def test_overfit_tiny_model():
    """Tiny config must memorise one batch; includes MTP loss and aux-free bias updates."""
    cfg = ModelConfig.tiny()
    m = build(cfg, mode="train")
    opt = torch.optim.AdamW(m.param_groups(0.0), lr=3e-3)
    ids = rand_ids(4, 65, cfg.vocab_size)
    losses = []
    for step in range(150):
        o = m(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=0.3)
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m.update_router_biases(1e-3)
        losses.append(o["main_loss"].item())
    _log("overfit tiny: main loss start", losses[0], float("inf"))
    _log("overfit tiny: main loss end", losses[-1], 0.5)
    assert losses[-1] < 0.5, losses[-1]
    assert any(r.expert_bias.abs().sum() > 0 for r in m.routers())


def test_param_groups():
    m = DeepSeekV3Mini(ModelConfig())
    decay, no_decay = m.param_groups(0.1)
    ids_no = {id(p) for p in no_decay["params"]}
    assert id(m.embed.weight) in ids_no
    assert all(id(r.centroids) in ids_no for r in m.routers())
    assert all(p.ndim >= 2 for p in decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(m.parameters()))


# =============================================================================
# CUDA benchmarks (runner only)
# =============================================================================
def bench_train_step(seq_len=1024, micro_batches=(4, 8, 12, 16), steps=5):
    if DEVICE.type != "cuda":
        print("bench_train_step: skipped (no CUDA)")
        return
    pol = resolve_precision("auto")
    print(f"bench_train_step: single GPU, {pol.name}, seq={seq_len}, MTP on, AdamW, fwd+bwd+step")
    for mbs in micro_batches:
        m = opt = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            m = build(ModelConfig(), mode="train")
            opt = torch.optim.AdamW(m.param_groups(0.1), lr=1e-4, fused=True)
            scaler = torch.amp.GradScaler("cuda", enabled=pol.use_grad_scaler)
            ids = rand_ids(mbs, seq_len + 1, 16384)
            for i in range(steps + 2):
                if i == 2:
                    torch.cuda.synchronize()
                    t0 = time.time()
                with pol.autocast():
                    loss = m(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=0.3)["loss"]
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                m.update_router_biases(1e-3)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / steps
            tok_s = mbs * seq_len / dt
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"  micro_bs={mbs:3d}: {tok_s:9,.0f} tok/s/GPU  {dt * 1e3:7.1f} ms/step  peak {peak:5.2f} GiB"
                  f"   (~{2 * tok_s * 3600 * 11.5 / 1e9:4.2f}B tokens per 11.5h on 2 GPUs)")
        except torch.cuda.OutOfMemoryError:
            print(f"  micro_bs={mbs:3d}: OOM")
        finally:
            del m, opt
            gc.collect()
            torch.cuda.empty_cache()


@torch.no_grad()
def bench_generate(B=64, P=128, N=256):
    if DEVICE.type != "cuda":
        print("bench_generate: skipped (no CUDA)")
        return
    pol = resolve_precision("auto")
    m = build(ModelConfig())
    m.strip_mtp()
    prompt = rand_ids(B, P, 16384)
    print(f"bench_generate: B={B}, prompt={P}, new={N}, {pol.name}, full model")
    for absorb in (False, True):
        with pol.autocast():
            m.generate(prompt[:, :16], max_new_tokens=4, absorb=absorb)     # warm-up
            torch.cuda.synchronize()
            t0 = time.time()
            m.generate(prompt, max_new_tokens=N, temperature=1.0, absorb=absorb)
            torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"  {'absorbed  ' if absorb else 'unabsorbed'}: {B * N / dt:8,.0f} new tok/s  ({dt:5.2f}s)")


# =============================================================================
# Runner
# =============================================================================
if __name__ == "__main__":
    print("=" * 80)
    print(f"torch {torch.__version__} | device: {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    print("=" * 80)
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS  {name:<52s} {time.time() - t0:6.2f}s")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print("-" * 80)
    print(f"{'metric':<54s} {'value':>11s} {'limit':>10s}")
    for n, v, lim in _METRICS:
        print(f"{n:<54s} {v:11.4g} {lim:10.3g}")
    print("=" * 80)
    bench_train_step()
    print("-" * 80)
    bench_generate()
    print("=" * 80)
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
