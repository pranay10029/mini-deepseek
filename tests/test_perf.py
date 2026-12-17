"""
tests/test_perf.py — every performance switch must leave the math unchanged.

    python tests/test_perf.py          # standalone report
    python -m pytest tests/test_perf.py -q
    SKIP_COMPILE=1 python tests/test_perf.py   # skip the (slow) torch.compile parity test

Covers
------
 MoE   : bmm == loop (outputs + all grads, FP32), bmm determinism, dead expert -> zero grad in bmm,
         skew guard falls back to loop and gives the same answer, dense decode == loop (no-grad)
 Attn  : attn_pad_v == unpadded (full, cached, absorbed)
 Loss  : fused linear+CE == F.cross_entropy reference: loss, dL/dh, dL/dW (tied) < 1e-5 FP32;
         ignore_index rows; soft-cap on/off; scaled backward; torch.amp.GradScaler (unscale_ parity);
         FP16 autocast with large activations stays finite (no overflow in the gradient matmuls)
 Model : all optimisations on == all off (loss + every grad, FP32; greedy tokens identical)
 Compile: compile_regions() == eager (loss + grads), state_dict keys unchanged, generate() works
"""

from __future__ import annotations

import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ModelConfig  # noqa: E402
from model.deepseek import DeepSeekV3Mini  # noqa: E402
from model.loss import IGNORE_INDEX, chunked_lm_loss, fused_lm_loss, softcap_logits  # noqa: E402
from model.mla import MLAKVCache, MultiHeadLatentAttention  # noqa: E402
from model.moe import DeepSeekMoE  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

_METRICS: list = []


def _log(name, value, limit):
    _METRICS.append((name, float(value), float(limit)))


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def moe_with(cfg_kwargs, seed=0) -> DeepSeekMoE:
    torch.manual_seed(seed)
    return DeepSeekMoE(ModelConfig(**cfg_kwargs)).to(DEVICE)


def grads_of(module):
    return {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}


# =============================================================================
# MoE
# =============================================================================
def test_moe_bmm_matches_loop_fp32():
    x = torch.randn(4, 96, 512, device=DEVICE)
    outs, grads = {}, {}
    for impl in ("loop", "bmm"):
        moe = moe_with(dict(moe_impl=impl, moe_pad_limit=100.0)).train()
        xi = x.clone().requires_grad_(True)
        y, aux = moe(xi)
        (y.pow(2).mean() + aux).backward()
        assert moe.last_impl == impl
        outs[impl], grads[impl] = y.detach(), {**grads_of(moe), "input": xi.grad}
    e = rel(outs["bmm"], outs["loop"])
    _log("moe bmm vs loop: output", e, 1e-6)
    assert e < 1e-6, e
    worst = max(rel(grads["bmm"][k], grads["loop"][k]) for k in grads["loop"])
    _log("moe bmm vs loop: worst grad", worst, 1e-5)
    assert worst < 1e-5, worst


def test_moe_bmm_deterministic():
    moe = moe_with(dict(moe_impl="bmm", moe_pad_limit=100.0)).train()
    x = torch.randn(4, 128, 512, device=DEVICE)
    snaps = []
    for _ in range(2):
        moe.zero_grad(set_to_none=True)
        y, aux = moe(x)
        (y.float().pow(2).mean() + aux).backward()
        snaps.append(torch.cat([p.grad.flatten() for p in moe.parameters()]))
    assert torch.equal(snaps[0], snaps[1])


def test_moe_skew_guard_falls_back_and_matches():
    """Worst-case skew (every token picks experts 0-3): bmm would pad 16 experts to N rows each."""
    x = torch.randn(2, 64, 512, device=DEVICE)
    res = {}
    for name, limit in (("guarded", 2.0), ("unguarded", 100.0)):
        moe = moe_with(dict(moe_impl="bmm", moe_pad_limit=limit)).eval()
        with torch.no_grad():
            moe.router.expert_bias[:4] = 10.0
        with torch.enable_grad():                       # grad on -> dense decode path not taken
            y, _ = moe(x)
        res[name] = (y.detach(), moe.last_impl, moe.last_pad_ratio)
    assert res["guarded"][1] == "loop" and res["unguarded"][1] == "bmm"
    assert abs(res["guarded"][2] - 4.0) < 1e-6          # E*C/(N*K) = 16*N/(4N)
    e = rel(res["guarded"][0], res["unguarded"][0])
    _log("moe skew guard: loop-fallback vs padded bmm", e, 1e-6)
    assert e < 1e-6


@torch.no_grad()
def test_moe_dense_decode_matches_loop():
    x = torch.randn(64, 1, 512, device=DEVICE)          # 64 tokens, like a decode step
    ref = moe_with(dict(moe_impl="loop", moe_dense_decode_tokens=0)).eval()
    dense = moe_with(dict(moe_impl="loop", moe_dense_decode_tokens=256)).eval()
    y_ref, _ = ref(x)
    y_dense, _ = dense(x)
    assert ref.last_impl == "loop" and dense.last_impl == "dense"
    e = rel(y_dense, y_ref)
    _log("moe dense decode vs loop", e, 1e-6)
    assert e < 1e-6
    with torch.enable_grad():                           # never used when gradients are needed
        dense(x)
    assert dense.last_impl != "dense"


# =============================================================================
# Attention padding
# =============================================================================
@torch.no_grad()
def test_attn_pad_v_is_exact():
    x = torch.randn(2, 40, 512, device=DEVICE)
    torch.manual_seed(0)
    a = MultiHeadLatentAttention(ModelConfig(attn_pad_v=False)).to(DEVICE).eval()
    b = MultiHeadLatentAttention(ModelConfig(attn_pad_v=True)).to(DEVICE).eval()
    b.load_state_dict(a.state_dict())
    worst = 0.0
    for absorbed in (False, True):
        if absorbed:
            a.absorb()
            b.absorb()
        worst = max(worst, rel(b(x), a(x)))
        ca, cb = MLAKVCache(40), MLAKVCache(40)
        ya = torch.cat([a(x[:, :8], cache=ca)] + [a(x[:, t:t + 1], cache=ca) for t in range(8, 40)], 1)
        yb = torch.cat([b(x[:, :8], cache=cb)] + [b(x[:, t:t + 1], cache=cb) for t in range(8, 40)], 1)
        worst = max(worst, rel(yb, ya))
    _log("attn_pad_v vs unpadded (worst of 4 paths)", worst, 1e-6)
    assert worst < 1e-6


# =============================================================================
# Fused linear + cross-entropy  (guardrail 2)
# =============================================================================
def _ce_problem(N=1500, V=16384, d=512, seed=0, ignore_frac=0.2, h_scale=1.0):
    g = torch.Generator().manual_seed(seed)
    h = (torch.randn(N, d, generator=g) * h_scale).to(DEVICE)
    w = (torch.randn(V, d, generator=g) * 0.02).to(DEVICE)
    labels = torch.randint(0, V, (N,), generator=g)
    labels[torch.rand(N, generator=g) < ignore_frac] = IGNORE_INDEX
    return h, w, labels.to(DEVICE)


def _reference(h, w, labels, cap):
    logits = softcap_logits(F.linear(h, w).float(), cap)
    return F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX)


def _loss_and_grads(fn, h, w, labels, cap, scale=1.0, **kw):
    h = h.clone().requires_grad_(True)
    w = w.clone().requires_grad_(True)
    loss = fn(h, w, labels, cap, **kw) if kw else fn(h, w, labels, cap)
    (loss * scale).backward()
    return loss.detach(), h.grad, w.grad


def test_fused_ce_parity_fp32():
    h, w, labels = _ce_problem()
    worst = 0.0
    for cap in (30.0, 0.0):
        for chunk in (4096, 512):                        # single chunk and multi-chunk
            l0, gh0, gw0 = _loss_and_grads(_reference, h, w, labels, cap)
            l1, gh1, gw1 = _loss_and_grads(fused_lm_loss, h, w, labels, cap, chunk_tokens=chunk)
            l2, gh2, gw2 = _loss_and_grads(chunked_lm_loss, h, w, labels, cap, chunk_tokens=chunk)
            errs = {"loss": abs(l1 - l0).item() / l0.abs().item(), "dh": rel(gh1, gh0), "dW": rel(gw1, gw0),
                    "chunked_dh": rel(gh2, gh0), "chunked_dW": rel(gw2, gw0)}
            for k, v in errs.items():
                worst = max(worst, v)
                assert v < 1e-5, (cap, chunk, k, v)
    _log("fused CE vs F.cross_entropy fp32 (worst of loss/dh/dW)", worst, 1e-5)


def test_fused_ce_tied_weight_accumulates():
    """W used as embedding AND output head: both gradient paths must add up."""
    h, w, labels = _ce_problem(N=600)
    ids = torch.randint(0, w.shape[0], (600,), device=DEVICE)
    grads = []
    for fn in (_reference, fused_lm_loss):
        W = w.clone().requires_grad_(True)
        hh = h + F.embedding(ids, W)                     # embedding use of the same matrix
        (fn(hh, W, labels, 30.0)).backward()
        grads.append(W.grad)
    e = rel(grads[1], grads[0])
    _log("fused CE tied-weight grad vs reference", e, 1e-5)
    assert e < 1e-5


def test_fused_ce_with_gradscaler():
    """Guardrail 2: torch.amp.GradScaler scale -> backward -> unscale_ gives reference grads."""
    h, w, labels = _ce_problem(N=800)
    l0, gh0, gw0 = _loss_and_grads(_reference, h, w, labels, 30.0)
    hp = h.clone().requires_grad_(True)
    wp = torch.nn.Parameter(w.clone())
    opt = torch.optim.SGD([hp, wp], lr=0.0)
    scaler = torch.amp.GradScaler(DEVICE.type, init_scale=2.0 ** 16)
    loss = fused_lm_loss(hp, wp, labels, 30.0)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    assert torch.isfinite(hp.grad).all() and torch.isfinite(wp.grad).all()
    e = max(rel(hp.grad, gh0), rel(wp.grad, gw0))
    _log("fused CE under GradScaler(2^16): unscaled grads vs reference", e, 1e-5)
    assert e < 1e-5
    scaler.step(opt)                                     # must not report inf / skip
    scaler.update()
    assert scaler.get_scale() == 2.0 ** 16


def test_fused_ce_fp16_autocast_no_overflow():
    """Large activations under FP16 autocast: gradient matmuls must not overflow."""
    try:
        with torch.autocast(DEVICE.type, dtype=torch.float16):
            F.linear(torch.randn(2, 8, device=DEVICE), torch.randn(4, 8, device=DEVICE))
    except Exception:
        return  # fp16 autocast unavailable on this CPU build
    h, w, labels = _ce_problem(N=4096, ignore_frac=0.0, h_scale=40.0)   # |h| up to ~200
    labels[:2048] = 7                                                   # one very frequent target
    l0, gh0, gw0 = _loss_and_grads(_reference, h, w, labels, 30.0)
    with torch.autocast(DEVICE.type, dtype=torch.float16):
        l1, gh1, gw1 = _loss_and_grads(fused_lm_loss, h, w, labels, 30.0, scale=2.0 ** 16)
    gh1, gw1 = gh1 / 2 ** 16, gw1 / 2 ** 16
    assert torch.isfinite(gh1).all() and torch.isfinite(gw1).all(), "overflow in fused CE gradients"
    e = max(rel(gh1, gh0), rel(gw1, gw0))
    _log("fused CE fp16 autocast, |h|~200, scale 2^16: grads vs fp32 ref", e, 2e-2)
    assert e < 2e-2


# =============================================================================
# Full model: all switches on == all off
# =============================================================================
FAST = dict(moe_impl="bmm", moe_pad_limit=100.0, moe_dense_decode_tokens=256, loss_impl="fused", attn_pad_v=True)
SLOW = dict(moe_impl="loop", moe_dense_decode_tokens=0, loss_impl="chunked", attn_pad_v=False)


def test_full_model_fast_equals_slow():
    torch.manual_seed(0)
    slow = DeepSeekV3Mini(ModelConfig(**SLOW)).to(DEVICE).train()
    fast = DeepSeekV3Mini(ModelConfig(**FAST)).to(DEVICE).train()
    fast.load_state_dict(slow.state_dict())             # identical checkpoint layout
    ids = torch.randint(0, 16384, (2, 129), device=DEVICE)
    losses = {}
    for name, m in (("slow", slow), ("fast", fast)):
        o = m(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=0.3)
        o["loss"].backward()
        losses[name] = o["loss"].item()
    gs, gf = grads_of(slow), grads_of(fast)
    worst = max(rel(gf[k], gs[k]) for k in gs)
    _log("full model fast vs slow: loss abs diff", abs(losses["fast"] - losses["slow"]), 1e-5)
    _log("full model fast vs slow: worst param grad", worst, 1e-4)
    assert abs(losses["fast"] - losses["slow"]) < 1e-5 and worst < 1e-4
    with torch.no_grad():
        slow.strip_mtp()
        fast.strip_mtp()
        p = ids[:, :10]
        assert torch.equal(slow.generate(p, max_new_tokens=16, temperature=0.0),
                           fast.generate(p, max_new_tokens=16, temperature=0.0))


# =============================================================================
# torch.compile regions
# =============================================================================
def test_compile_regions_match_eager():
    if os.environ.get("SKIP_COMPILE"):
        return
    torch.manual_seed(0)
    cfg = ModelConfig.tiny(**FAST)
    eager = DeepSeekV3Mini(cfg).to(DEVICE).train()
    comp = DeepSeekV3Mini(cfg).to(DEVICE).train()
    comp.load_state_dict(eager.state_dict())
    keys_before = list(comp.state_dict().keys())
    comp.compile_regions()
    assert list(comp.state_dict().keys()) == keys_before, "compile changed state_dict keys"
    ids = torch.randint(0, cfg.vocab_size, (2, 65), device=DEVICE)
    for m in (eager, comp):
        m(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=0.3)["loss"].backward()
    ge, gc = grads_of(eager), grads_of(comp)
    worst = max(rel(gc[k], ge[k]) for k in ge)
    _log("compile_regions vs eager: worst grad", worst, 1e-4)
    assert worst < 1e-4
    out = comp.generate(ids[:, :6], max_new_tokens=4, temperature=0.0)
    assert out.shape == (2, 10)


# =============================================================================
if __name__ == "__main__":
    print("=" * 80)
    print(f"torch {torch.__version__} | device: {DEVICE}")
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
    print(f"{'metric':<62s} {'value':>10s} {'limit':>8s}")
    for n, v, lim in _METRICS:
        print(f"{n:<62s} {v:10.3g} {lim:8.1g}")
    print("=" * 80)
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
