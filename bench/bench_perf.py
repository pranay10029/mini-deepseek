"""
bench/bench_perf.py — measure the 5 performance switches on the real hardware and recommend defaults.

Kaggle T4 (single GPU is enough; ~10-15 min incl. torch.compile warm-up):
    !python bench/bench_perf.py
    !python bench/bench_perf.py --no-compile          # skip the compile variant
CPU smoke run (tiny model, checks the script itself):
    python bench/bench_perf.py --dry-run

Sections
--------
 1. Attention kernel probe   : which SDPA backends accept our shapes (q/k 96, v 64) with and without V padding
 2. Profiler breakdown       : where GPU time goes in one training step (baseline vs optimised)
 3. Cumulative training table: baseline -> +attn_pad_v -> +moe bmm -> +fused CE -> +compile (tok/s, peak VRAM)
 4. Generation table         : loop vs dense-expert decode, absorbed vs not, V padding (new tok/s)
 5. Guardrail 1 (VRAM)       : peak memory of the bmm MoE under fresh, skewed and worst-case routing
 6. Guardrail 2 (fused CE)   : FP32 parity < 1e-5, and FP16 autocast + GradScaler parity vs FP32 reference
 7. Recommendation           : flags that cleared the >= 5% bar
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import traceback
from dataclasses import asdict
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ModelConfig, resolve_precision  # noqa: E402
from model.deepseek import DeepSeekV3Mini  # noqa: E402
from model.loss import IGNORE_INDEX, fused_lm_loss, softcap_logits  # noqa: E402

# ---------------------------------------------------------------------------------------------
BASE = dict(moe_impl="loop", moe_dense_decode_tokens=0, loss_impl="chunked", attn_pad_v=False)
GIB = 2 ** 30
VRAM_LIMIT_GIB = 14.5


def hr(title: str = "", ch: str = "=") -> None:
    print(ch * 96 if not title else f"{ch * 3} {title} {ch * (91 - len(title))}", flush=True)


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_gib() -> float:
    return torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else float("nan")


class Ctx:
    def __init__(self, args):
        self.args = args
        self.dev = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
        self.pol = resolve_precision("auto") if self.dev.type == "cuda" else resolve_precision("fp32")
        self.base_cfg = ModelConfig.tiny() if args.dry_run else ModelConfig()

    def cfg(self, **kw) -> ModelConfig:
        d = asdict(self.base_cfg)
        d.update(kw)
        return ModelConfig(**d)

    def model(self, cfg: ModelConfig, seed: int = 0) -> DeepSeekV3Mini:
        torch.manual_seed(seed)
        return DeepSeekV3Mini(cfg).to(self.dev).train()

    def ids(self, B: int, T: int, seed: int = 0) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, self.base_cfg.vocab_size, (B, T), generator=g).to(self.dev)


# =============================================================================================
# Training-step runner
# =============================================================================================
def run_train(ctx: Ctx, cfg: ModelConfig, compile_: bool = False, warm: int = 2, meas: int = 5,
              bias_setup=None, gamma: float = 1e-3, mtp_lambda: float = 0.3) -> Dict:
    cleanup()
    a = ctx.args
    model = opt = None
    try:
        model = ctx.model(cfg)
        if bias_setup is not None:
            with torch.no_grad():
                for r in model.routers():
                    bias_setup(r.expert_bias)
        if compile_:
            model.compile_regions()
            warm = max(warm, 3)
        fused_ok = ctx.dev.type == "cuda"
        opt = torch.optim.AdamW(model.param_groups(0.1), lr=1e-4, fused=fused_ok)
        scaler = torch.amp.GradScaler("cuda", enabled=ctx.pol.use_grad_scaler) if ctx.dev.type == "cuda" else None
        ids = ctx.ids(a.mbs, a.seq + 1)
        times, impls, pad_ratios, maxvio = [], [], [], float("nan")
        for i in range(warm + meas):
            sync()
            t0 = time.time()
            with ctx.pol.autocast():
                loss = model(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=mtp_lambda if cfg.use_mtp else 0.0)["loss"]
            (scaler.scale(loss) if scaler else loss).backward()
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            stats = model.update_router_biases(gamma)
            sync()
            times.append(time.time() - t0)
            if i >= warm:
                moe_blocks = [b.ffn for b in model.layers if b.is_moe]
                impls += [m.last_impl for m in moe_blocks]
                pad_ratios += [m.last_pad_ratio for m in moe_blocks]
                maxvio = stats.get("moe/maxvio_mean", float("nan"))
        dt = sum(times[warm:]) / meas
        return dict(ok=True, tok_s=a.mbs * a.seq / dt, ms=dt * 1e3, first_s=times[0], peak=peak_gib(),
                    loss=loss.item(), impl_mix=_mix(impls), pad_ratio=_mean(pad_ratios), maxvio=maxvio)
    except torch.cuda.OutOfMemoryError:
        return dict(ok=False, err="OOM", peak=peak_gib())
    except Exception as e:                                    # e.g. compile failure on this stack
        return dict(ok=False, err=f"{type(e).__name__}: {str(e).splitlines()[0][:120]}", peak=peak_gib())
    finally:
        del model, opt
        cleanup()


def _mix(xs: List[str]) -> str:
    if not xs:
        return "-"
    return " ".join(f"{k}:{xs.count(k) / len(xs):.0%}" for k in sorted(set(xs)))


def _mean(xs: List[float]) -> float:
    xs = [x for x in xs if x > 0]
    return sum(xs) / len(xs) if xs else float("nan")


# =============================================================================================
# 1. Attention kernel probe
# =============================================================================================
def attention_probe(ctx: Ctx) -> Dict[str, bool]:
    hr("1. SDPA kernel probe (fp16, fwd+bwd for training shapes, fwd for decode)")
    if ctx.dev.type != "cuda":
        print("skipped (no CUDA)")
        return {}
    from torch.nn.attention import SDPBackend, sdpa_kernel
    a = ctx.args
    backends = [("default", None), ("math", SDPBackend.MATH), ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
                ("flash", SDPBackend.FLASH_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION)]
    H = 8
    cases = [
        ("train causal  qk96 v64 ", a.mbs, a.seq, a.seq, 96, 64, "causal", True),
        ("train causal  qk96 v96 ", a.mbs, a.seq, a.seq, 96, 96, "causal", True),
        ("grpo  padmask qk96 v64 ", 16, 768, 768, 96, 64, "mask", True),
        ("grpo  padmask qk96 v96 ", 16, 768, 768, 96, 96, "mask", True),
        ("decode absorb qk160 v128", 64, 1, 768, 160, 128, "none", False),
        ("decode absorb qk160 v160", 64, 1, 768, 160, 160, "none", False),
    ]
    results: Dict[str, Dict[str, Optional[float]]] = {}
    # warm-up: the first SDPA call pays one-off init costs (skewed the first row in the first T4 run)
    _w = torch.randn(2, H, 64, 96, device="cuda", dtype=torch.float16, requires_grad=True)
    for _ in range(3):
        F.scaled_dot_product_attention(_w, _w, _w[..., :64], is_causal=True).float().sum().backward()
    sync()
    print(f"{'case':<26s}" + "".join(f"{n:>15s}" for n, _ in backends))
    for name, B, T, S, dqk, dv, mode, bwd in cases:
        row = {}
        q = torch.randn(B, H, T, dqk, device="cuda", dtype=torch.float16, requires_grad=bwd)
        k = torch.randn(B, H, S, dqk, device="cuda", dtype=torch.float16, requires_grad=bwd)
        v = torch.randn(B, H, S, dv, device="cuda", dtype=torch.float16, requires_grad=bwd)
        mask = None
        if mode == "mask":
            valid = torch.ones(B, S, dtype=torch.bool, device="cuda")
            valid[: B // 2, :64] = False
            causal = torch.ones(T, S, dtype=torch.bool, device="cuda").tril()
            mask = (causal[None] & valid[:, None]) | torch.eye(T, S, dtype=torch.bool, device="cuda")[None]
            mask = mask[:, None]
        for bname, be in backends:
            def go():
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=(mode == "causal"),
                                                   scale=dqk ** -0.5)
                if bwd:
                    o.float().sum().backward()
            try:
                cm = sdpa_kernel([be]) if be is not None else torch.enable_grad()
                with cm:
                    go()
                    sync()
                    t0 = time.time()
                    for _ in range(3):
                        go()
                    sync()
                row[bname] = (time.time() - t0) / 3 * 1e3
            except Exception:
                row[bname] = None
            q.grad = k.grad = v.grad = None
        results[name] = row
        print(f"{name:<26s}" + "".join(f"{('%.2f ms' % t) if t is not None else 'unsupported':>15s}"
                                       for t in (row[n] for n, _ in backends)))
        del q, k, v, mask
        cleanup()
    t64 = results["train causal  qk96 v64 "]["default"]
    t96 = results["train causal  qk96 v96 "]["default"]
    pad_helps = t64 is not None and t96 is not None and t96 < 0.95 * t64
    eff64 = results["train causal  qk96 v64 "]["mem_efficient"] is not None
    print(f"-> mem-efficient kernel accepts v=64 as-is: {eff64};  default with v padded to 96 is "
          f"{'FASTER' if pad_helps else 'not faster'} ({t96:.2f} vs {t64:.2f} ms)" if t64 and t96 else "")
    return {"pad_helps": pad_helps}


# =============================================================================================
# 2. Profiler breakdown
# =============================================================================================
CATS = [
    ("attention", ("scaled_dot_product", "efficient_attention", "flash_attention", "_efficient", "cudnn_attention",
                   "fmha", "attention")),
    ("matmul", ("aten::mm", "aten::bmm", "aten::addmm", "aten::baddbmm", "gemm", "aten::_grouped_mm")),
    ("loss/softmax", ("log_softmax", "nll_loss", "logsumexp", "softmax", "aten::exp", "cross_entropy")),
    ("moe dispatch", ("index", "sort", "bincount", "gather", "scatter", "topk", "aten::cat", "cumsum")),
    ("optimizer", ("adam", "_foreach", "_amp_", "unscale", "norm")),
    ("casts/copies", ("copy_", "_to_copy", "aten::to", "contiguous", "clone")),
    ("comms", ("nccl", "allreduce", "all_reduce")),
]


def _categorize(name: str) -> str:
    n = name.lower()
    for cat, keys in CATS:
        if any(k in n for k in keys):
            return cat
    return "elementwise/other"


def profile_step(ctx: Ctx, cfg: ModelConfig, label: str, top: int = 12) -> None:
    from torch.profiler import ProfilerActivity, profile
    cleanup()
    a = ctx.args
    model = ctx.model(cfg)
    opt = torch.optim.AdamW(model.param_groups(0.1), lr=1e-4, fused=ctx.dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=ctx.pol.use_grad_scaler) if ctx.dev.type == "cuda" else None
    ids = ctx.ids(a.mbs, a.seq + 1)

    def step():
        with ctx.pol.autocast():
            loss = model(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=0.3)["loss"]
        (scaler.scale(loss) if scaler else loss).backward()
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        opt.zero_grad(set_to_none=True)
        model.update_router_biases(1e-3)

    for _ in range(2):
        step()
    sync()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if ctx.dev.type == "cuda" else [])
    n = 2
    with profile(activities=acts) as prof:
        t0 = time.time()
        for _ in range(n):
            step()
        sync()
        wall = (time.time() - t0) / n * 1e3
    use_dev = ctx.dev.type == "cuda"

    def self_t(e) -> float:
        if use_dev:
            return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0.0)
        return e.self_cpu_time_total

    # Only aten:: rows: each CUDA kernel also appears as its own row with the same device time,
    # so summing every row double-counts (the first T4 run showed "GPU busy ~194%").
    evts = [e for e in prof.key_averages() if self_t(e) > 0 and e.key.startswith("aten::")]
    total = sum(self_t(e) for e in evts) / n / 1e3                 # ms per step
    cats: Dict[str, float] = {}
    for e in evts:
        c = _categorize(e.key)
        cats[c] = cats.get(c, 0.0) + self_t(e) / n / 1e3
    hr(f"2. profile: {label}", "-")
    print(f"wall {wall:.1f} ms/step (profiler on) | {'GPU kernel' if use_dev else 'CPU self'} time "
          f"{total:.1f} ms/step | GPU busy ~{100 * total / wall:.0f}%" if use_dev else f"wall {wall:.1f} ms")
    for c, v in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"   {c:<20s} {v:8.1f} ms  {100 * v / max(total, 1e-9):5.1f}%")
    print(f"   top {top} ops by self {'device' if use_dev else 'CPU'} time:")
    for e in sorted(evts, key=lambda e: -self_t(e))[:top]:
        print(f"     {e.key[:58]:<58s} {self_t(e) / n / 1e3:8.2f} ms  x{e.count // n}")
    del model, opt
    cleanup()


# =============================================================================================
# 4. Generation
# =============================================================================================
@torch.no_grad()
def run_generate(ctx: Ctx, cfg: ModelConfig, absorb: bool, B: int, P: int, N: int) -> Dict:
    cleanup()
    model = None
    try:
        model = ctx.model(cfg)
        model.strip_mtp()
        prompt = ctx.ids(B, P, seed=3)
        with ctx.pol.autocast():
            model.generate(prompt[:, :16], max_new_tokens=4, absorb=absorb)
            sync()
            t0 = time.time()
            out = model.generate(prompt, max_new_tokens=N, temperature=1.0, absorb=absorb)
            sync()
        dt = time.time() - t0
        return dict(ok=True, tok_s=B * (out.shape[1] - P) / dt, s=dt, peak=peak_gib())
    except torch.cuda.OutOfMemoryError:
        return dict(ok=False, err="OOM")
    finally:
        del model
        cleanup()


# =============================================================================================
# 6. Fused CE parity on device
# =============================================================================================
def fused_ce_parity(ctx: Ctx) -> Dict[str, float]:
    hr("6. Guardrail 2: fused linear+CE gradient parity")
    dev = ctx.dev
    out = {}

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()

    # (a) FP32, no autocast, realistic sizes
    g = torch.Generator().manual_seed(0)
    N, V, d = (4096, ctx.base_cfg.vocab_size, ctx.base_cfg.d_model)
    h = torch.randn(N, d, generator=g).to(dev)
    w = (torch.randn(V, d, generator=g) * 0.02).to(dev)
    lab = torch.randint(0, V, (N,), generator=g).to(dev)
    lab[::5] = IGNORE_INDEX

    def ref_fn(hh, ww):
        return F.cross_entropy(softcap_logits(F.linear(hh, ww).float(), 30.0), lab, ignore_index=IGNORE_INDEX)

    res = {}
    for name, fn in (("ref", ref_fn), ("fused", lambda hh, ww: fused_lm_loss(hh, ww, lab, 30.0))):
        hh, ww = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
        loss = fn(hh, ww)
        loss.backward()
        res[name] = (loss.detach(), hh.grad, ww.grad)
    out["fp32 loss rel"] = abs(res["fused"][0] - res["ref"][0]).item() / res["ref"][0].item()
    out["fp32 dL/dh rel"] = rel(res["fused"][1], res["ref"][1])
    out["fp32 dL/dW rel"] = rel(res["fused"][2], res["ref"][2])

    # (b) full model: FP32 reference vs {chunked, fused} under the session's AMP + GradScaler
    cfg_c = ctx.cfg(**{**BASE, "loss_impl": "chunked"})
    cfg_f = ctx.cfg(**{**BASE, "loss_impl": "fused"})
    ids = ctx.ids(4 if not ctx.args.dry_run else 2, 257 if not ctx.args.dry_run else 65, seed=5)
    grads = {}
    for name, cfg, amp in (("fp32 ref", cfg_c, False), ("chunked amp", cfg_c, True), ("fused amp", cfg_f, True)):
        model = ctx.model(cfg)
        hidden = {}

        def keep_hidden(_m, _i, o):
            o.retain_grad()
            hidden["h"] = o                                  # returns None -> output unchanged

        hook = model.norm.register_forward_hook(keep_hidden)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        scaler = (torch.amp.GradScaler("cuda", init_scale=2.0 ** 16, enabled=ctx.pol.use_grad_scaler)
                  if (amp and dev.type == "cuda") else None)
        ctxm = ctx.pol.autocast() if amp else torch.autocast(dev.type, enabled=False)
        with ctxm:
            loss = model(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=0.3)["loss"]
        (scaler.scale(loss) if scaler else loss).backward()
        hgrad = hidden["h"].grad.detach().clone()
        if scaler:
            scaler.unscale_(opt)
            hgrad = hgrad / scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            out[f"{name}: scaler scale after step (2^16 = no overflow)"] = scaler.get_scale()
        grads[name] = (model.embed.weight.grad.detach().clone(), hgrad,
                       all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        hook.remove()
        del model, opt
        cleanup()
    for name in ("chunked amp", "fused amp"):
        out[f"{name}: head/embed grad vs fp32 ref"] = rel(grads[name][0], grads["fp32 ref"][0])
        out[f"{name}: final-hidden grad vs fp32 ref"] = rel(grads[name][1], grads["fp32 ref"][1])
        out[f"{name}: all grads finite"] = float(grads[name][2])
    for k, v in out.items():
        print(f"   {k:<58s} {v:12.4g}")
    ok = out["fp32 dL/dh rel"] < 1e-5 and out["fp32 dL/dW rel"] < 1e-5 and out["fp32 loss rel"] < 1e-5
    worse = (out["fused amp: head/embed grad vs fp32 ref"] > 1.5 * out["chunked amp: head/embed grad vs fp32 ref"] + 1e-6)
    print(f"-> FP32 parity < 1e-5: {'PASS' if ok else 'FAIL'};  fused under AMP no worse than chunked: "
          f"{'PASS' if not worse else 'CHECK'}")
    out["_pass"] = float(ok and not worse)
    return out


# =============================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbs", type=int, default=12)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true", help="tiny model on CPU, checks the script only")
    args = ap.parse_args()
    if args.dry_run:
        args.mbs, args.seq, args.steps, args.warm, args.gen_batch = 2, 64, 2, 1, 4
    ctx = Ctx(args)
    hr()
    gpu = torch.cuda.get_device_name(0) if ctx.dev.type == "cuda" else "cpu"
    print(f"bench_perf | torch {torch.__version__} | {gpu} | precision {ctx.pol.name} | "
          f"micro_bs={args.mbs} seq={args.seq} | MTP on")
    hr()

    probe = attention_probe(ctx)

    if not args.no_profile:
        hr("2. Profiler breakdown (one training step)")
        profile_step(ctx, ctx.cfg(**BASE), "BASELINE (loop MoE, chunked CE)")
        profile_step(ctx, ctx.cfg(moe_impl="bmm", loss_impl="fused", attn_pad_v=bool(probe.get("pad_helps")),
                                  moe_dense_decode_tokens=256), "OPTIMISED, eager")

    # ---- 3. cumulative training table ----------------------------------------------------------
    hr("3. Cumulative training table (single GPU, fwd+bwd+AdamW+bias update)")
    steps = [
        ("baseline", dict(BASE), False),
        ("+ attn_pad_v", dict(BASE, attn_pad_v=True), False),
        ("+ moe bmm", dict(BASE, attn_pad_v=True, moe_impl="bmm"), False),
        ("+ fused CE", dict(BASE, attn_pad_v=True, moe_impl="bmm", loss_impl="fused"), False),
    ]
    if not args.no_compile:
        steps.append(("+ compile_regions", dict(BASE, attn_pad_v=True, moe_impl="bmm", loss_impl="fused"), True))
        steps.append(("LOCKED DEFAULTS", dict(BASE, moe_impl="bmm", moe_dense_decode_tokens=256), True))
    print(f"{'variant':<20s}{'tok/s/GPU':>11s}{'ms/step':>9s}{'vs prev':>9s}{'vs base':>9s}{'peak GiB':>10s}"
          f"{'1st step s':>11s}  moe impl")
    table, prev, base_tok = [], None, None
    for name, kw, comp in steps:
        r = run_train(ctx, ctx.cfg(**kw), compile_=comp, warm=args.warm, meas=args.steps)
        if not r["ok"]:
            print(f"{name:<20s}  FAILED: {r['err']}")
            table.append((name, kw, comp, None))
            continue
        base_tok = base_tok or r["tok_s"]
        d_prev = (r["tok_s"] / prev - 1) if prev else 0.0
        print(f"{name:<20s}{r['tok_s']:11,.0f}{r['ms']:9.1f}{d_prev:+9.1%}{r['tok_s'] / base_tok - 1:+9.1%}"
              f"{r['peak']:10.2f}{r['first_s']:11.1f}  {r['impl_mix']}")
        table.append((name, kw, comp, r))
        prev = r["tok_s"]
    best = [t for t in table if t[3] is not None]
    if best:
        bname, bkw, bcomp, br = max(best, key=lambda t: t[3]["tok_s"])
        r = run_train(ctx, ctx.cfg(**bkw, use_mtp=False), compile_=bcomp, warm=args.warm, meas=args.steps)
        if r["ok"]:
            print(f"{'(best, MTP off)':<20s}{r['tok_s']:11,.0f}{r['ms']:9.1f}{'':>9s}{r['tok_s'] / base_tok - 1:+9.1%}"
                  f"{r['peak']:10.2f}{r['first_s']:11.1f}  {r['impl_mix']}")
        tokens_11h = 2 * br["tok_s"] * 3600 * 11.5 / 1e9
        print(f"-> best: '{bname}' ~{br['tok_s']:,.0f} tok/s/GPU -> ~{tokens_11h:.2f}B tokens per 11.5 h on 2 GPUs "
              f"(ideal DDP scaling)")

    # ---- 4. generation ---------------------------------------------------------------------------
    hr("4. Generation (prompt 128, 256 new tokens, temperature 1.0)")
    P, NNEW = (128, 256) if not args.dry_run else (8, 8)
    gens = [
        ("loop decode, unabsorbed", dict(BASE), False),
        ("loop decode, absorbed", dict(BASE), True),
        ("dense decode, absorbed", dict(BASE, moe_dense_decode_tokens=256), True),
        ("dense decode, absorbed, pad_v", dict(BASE, moe_dense_decode_tokens=256, attn_pad_v=True), True),
    ]
    gen_res = {}
    print(f"{'variant':<34s}{'B':>5s}{'new tok/s':>12s}{'seconds':>9s}{'vs first':>10s}")
    first = None
    for name, kw, absorb in gens:
        r = run_generate(ctx, ctx.cfg(**kw), absorb, args.gen_batch, P, NNEW)
        gen_res[name] = r
        if r["ok"]:
            first = first or r["tok_s"]
            print(f"{name:<34s}{args.gen_batch:5d}{r['tok_s']:12,.0f}{r['s']:9.2f}{r['tok_s'] / first - 1:+10.1%}")
        else:
            print(f"{name:<34s}  FAILED: {r['err']}")
    big = 2 * args.gen_batch
    r = run_generate(ctx, ctx.cfg(**dict(BASE, moe_dense_decode_tokens=256)), True, big, P, NNEW)
    if r["ok"]:
        print(f"{'dense decode, absorbed (GRPO size)':<34s}{big:5d}{r['tok_s']:12,.0f}{r['s']:9.2f}")

    # ---- 5. guardrail 1: VRAM under routing skew -------------------------------------------------
    hr("5. Guardrail 1: peak VRAM of bmm MoE under routing skew (gamma=0, bias held fixed)")
    fast = dict(moe_impl="bmm", loss_impl="fused", attn_pad_v=False, moe_dense_decode_tokens=256)
    scenarios = [
        ("fresh router (natural)", None, 2.0),
        ("mild skew   b[0:4]+=0.01", lambda b: b[:4].add_(0.01), 2.0),
        ("strong skew b[0:4]+=0.03", lambda b: b[:4].add_(0.03), 2.0),
        ("severe skew b[0:4]+=0.10", lambda b: b[:4].add_(0.10), 2.0),
        ("WORST: all tokens -> e0-3", lambda b: b[:4].add_(10.0), 2.0),
        ("WORST, guard disabled", lambda b: b[:4].add_(10.0), 100.0),
    ]
    print(f"{'scenario':<28s}{'pad ratio':>10s}{'MaxVio':>8s}{'peak GiB':>10s}{'tok/s':>9s}  impl used")
    worst_guarded = 0.0
    for name, setup, limit in scenarios:
        r = run_train(ctx, ctx.cfg(**fast, moe_pad_limit=limit), warm=1, meas=2, bias_setup=setup, gamma=0.0)
        if r["ok"]:
            if limit <= 2.0:
                worst_guarded = max(worst_guarded, r["peak"])
            print(f"{name:<28s}{r['pad_ratio']:10.2f}{r['maxvio']:8.2f}{r['peak']:10.2f}{r['tok_s']:9,.0f}  {r['impl_mix']}")
        else:
            print(f"{name:<28s}{'':>10s}{'':>8s}{r['peak']:10.2f}{'':>9s}  {r['err']}")
    if ctx.dev.type == "cuda":
        print(f"-> worst guarded peak {worst_guarded:.2f} GiB vs limit {VRAM_LIMIT_GIB} GiB: "
              f"{'PASS' if worst_guarded < VRAM_LIMIT_GIB else 'FAIL - lower micro_bs or moe_pad_limit'}")

    # ---- 6. guardrail 2 ------------------------------------------------------------------------------
    parity = fused_ce_parity(ctx)

    # ---- 7. recommendation -------------------------------------------------------------------------
    hr("7. Recommended defaults (keep a switch if it gave >= 5% on this hardware)")
    rec = {}
    by = {name: t for name, *t in table}

    def gain(a, b):
        ra, rb = by.get(a, [None, None, None])[2], by.get(b, [None, None, None])[2]
        return (rb["tok_s"] / ra["tok_s"] - 1) if (ra and rb) else None

    g_pad, g_bmm, g_ce = gain("baseline", "+ attn_pad_v"), gain("+ attn_pad_v", "+ moe bmm"), gain("+ moe bmm", "+ fused CE")
    g_comp = gain("+ fused CE", "+ compile_regions")
    rec["attn_pad_v"] = bool(g_pad is not None and g_pad >= 0.05)        # end-to-end table decides
    rec["moe_impl"] = "bmm" if (g_bmm is not None and g_bmm >= 0.05) else "loop"
    ce_mem = (by.get("+ fused CE", [0, 0, None])[2] or {}).get("peak", 0) < (by.get("+ moe bmm", [0, 0, None])[2] or {}).get("peak", 0) - 0.5
    rec["loss_impl"] = "fused" if ((g_ce is not None and g_ce >= 0.05) or (g_ce is not None and g_ce >= 0 and ce_mem)) and parity.get("_pass") else "chunked"
    gl, gd = gen_res.get("loop decode, absorbed"), gen_res.get("dense decode, absorbed")
    g_dense = (gd["tok_s"] / gl["tok_s"] - 1) if (gl and gd and gl["ok"] and gd["ok"]) else None
    rec["moe_dense_decode_tokens"] = 256 if (g_dense is not None and g_dense >= 0.05) else 0
    rec["--compile"] = bool(g_comp is not None and g_comp >= 0.05)
    fmt = lambda g: "n/a" if g is None else f"{g:+.1%}"  # noqa: E731
    print(f"   attn_pad_v              {fmt(g_pad):>8s}  -> {rec['attn_pad_v']}")
    print(f"   moe_impl                {fmt(g_bmm):>8s}  -> {rec['moe_impl']!r}")
    print(f"   loss_impl               {fmt(g_ce):>8s}  -> {rec['loss_impl']!r}   (fused-CE parity pass: {bool(parity.get('_pass'))})")
    print(f"   moe_dense_decode_tokens {fmt(g_dense):>8s}  -> {rec['moe_dense_decode_tokens']}   (generation)")
    print(f"   --compile               {fmt(g_comp):>8s}  -> {rec['--compile']}")
    hr()
    print("RECOMMENDED =", rec)
    hr()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
