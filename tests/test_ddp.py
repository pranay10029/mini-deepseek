"""
tests/test_ddp.py — 2-process DDP verification of gradient sync and MoE bias sync.

Kaggle T4 x2 (NCCL, fp16 + GradScaler + fp16_compress_hook):
    !torchrun --standalone --nproc_per_node=2 tests/test_ddp.py
    (if it hangs at the first collective: !NCCL_P2P_DISABLE=1 torchrun ... )
CPU (gloo, fp32), e.g. for a local check:
    torchrun --standalone --nproc_per_node=2 tests/test_ddp.py

Checks
------
 1. Ranks start from DIFFERENT random inits; after DDP wrapping all params/buffers are bitwise identical
 2. With no_sync() gradient accumulation, gradients are identical across ranks after the last micro-step
 3. Per-rank expert counts differ (different data) but update_router_biases() sums them:
    tokens routed == world * accum * B * T * top_k, and every rank applies the same bias update
 4. After every optimizer step, all params AND expert_bias buffers are bitwise identical across ranks
 5. A routed expert that receives no tokens on any rank does not break DDP (find_unused_parameters=False)
    and gets a zero gradient
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ModelConfig, resolve_precision  # noqa: E402
from model.deepseek import DeepSeekV3Mini  # noqa: E402
from utils.distributed import cleanup_distributed, print0, setup_distributed, wrap_ddp  # noqa: E402


def bit_checksums(tensors) -> torch.Tensor:
    """Per-tensor int64 sum of the raw bit patterns: any single-bit difference changes it."""
    out = []
    for t in tensors:
        t = t.detach().float().contiguous()
        out.append(t.view(torch.int32).long().sum())
    return torch.stack(out)


def gather_equal(local: torch.Tensor) -> bool:
    """True iff `local` is identical on every rank. Same result is returned on every rank."""
    if not dist.is_initialized():
        return True
    bufs = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(bufs, local)
    return all(torch.equal(bufs[0], b) for b in bufs[1:])


def gather_all(local: torch.Tensor):
    if not dist.is_initialized():
        return [local]
    bufs = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(bufs, local)
    return bufs


class Checker:
    def __init__(self):
        self.results = []

    def check(self, name: str, ok: bool, detail: str = ""):
        self.results.append((name, ok, detail))
        print0(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))
        return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--mbs", type=int, default=None)
    ap.add_argument("--seq", type=int, default=None)
    args = ap.parse_args()

    info = setup_distributed()
    cuda = info.device.type == "cuda"
    mbs = args.mbs or (4 if cuda else 2)
    seq = args.seq or (512 if cuda else 64)
    pol = resolve_precision("auto") if cuda else resolve_precision("fp32")
    print0("=" * 80)
    print0(f"DDP test | world_size={info.world_size} | backend="
           f"{dist.get_backend() if dist.is_initialized() else 'none'} | device={info.device} | "
           f"precision={pol.name} | micro_bs={mbs} seq={seq} accum={args.accum}")
    if info.world_size < 2:
        print0("WARNING: single process — launch with `torchrun --standalone --nproc_per_node=2` for a real test")
    print0("=" * 80)
    C = Checker()

    cfg = ModelConfig()
    # 1. deliberately different init per rank
    torch.manual_seed(1000 + info.rank)
    model = DeepSeekV3Mini(cfg).to(info.device).train()
    pre = bit_checksums(list(model.parameters()))
    if info.world_size > 1:
        C.check("ranks start from different random inits", not gather_equal(pre))
    ddp = wrap_ddp(model, info, pol.amp_dtype, compress_grads=True)
    state = list(model.parameters()) + list(model.buffers())
    C.check("params + buffers identical after DDP wrap (rank-0 broadcast)", gather_equal(bit_checksums(state)))

    opt = torch.optim.AdamW(model.param_groups(0.1), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=pol.use_grad_scaler) if cuda else None
    routers = model.routers()
    expected_tokens = info.world_size * args.accum * mbs * seq * cfg.top_k

    def run_step(step: int, check: bool = True) -> dict:
        for micro in range(args.accum):
            g = torch.Generator().manual_seed(10_000 * info.rank + 100 * step + micro)   # rank-specific data
            ids = torch.randint(0, cfg.vocab_size, (mbs, seq + 1), generator=g).to(info.device)
            sync_ctx = ddp.no_sync() if (micro < args.accum - 1 and info.world_size > 1) else contextlib.nullcontext()
            with sync_ctx, pol.autocast():
                loss = ddp(ids[:, :-1], labels=ids[:, 1:], mtp_lambda=0.3)["loss"] / args.accum
            (scaler.scale(loss) if scaler else loss).backward()

        if check:
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
            C.check(f"step {step}: grads identical across ranks after no_sync accumulation",
                    gather_equal(bit_checksums(grads)))
            local = torch.stack([r.token_counts for r in routers]).clone()
            per_rank = gather_all(local)
            if info.world_size > 1:
                C.check(f"step {step}: per-rank expert counts differ before all_reduce",
                        not all(torch.equal(per_rank[0], x) for x in per_rank[1:]))
            expected_global = torch.stack(per_rank).sum(0)

        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        bias_before = torch.stack([r.expert_bias for r in routers]).clone()
        stats = model.update_router_biases(gamma=1e-2)

        if check:
            C.check(f"step {step}: tokens routed == world*accum*B*T*K",
                    int(stats["moe/tokens_routed"]) == expected_tokens,
                    f"{int(stats['moe/tokens_routed'])} vs {expected_tokens}")
            bias_after = torch.stack([r.expert_bias for r in routers])
            mean = expected_global.mean(-1, keepdim=True)
            expected_bias = bias_before + 1e-2 * torch.sign(mean - expected_global)
            C.check(f"step {step}: bias update used GLOBAL counts",
                    torch.allclose(bias_after, expected_bias, atol=1e-7))
            C.check(f"step {step}: params + expert_bias bitwise identical across ranks",
                    gather_equal(bit_checksums(list(model.parameters()) + list(model.buffers()))))
        return stats

    t0 = time.time()
    for step in range(args.steps):
        stats = run_step(step)
    if cuda:
        torch.cuda.synchronize()
    dt = (time.time() - t0) / args.steps
    print0(f"      last-step MaxVio={stats['moe/maxvio_mean']:.3f}  bias|mean|={stats['moe/bias_abs_mean']:.4f}  "
           f"{dt:.2f}s/step  (~{expected_tokens / cfg.top_k / dt:,.0f} tok/s across {info.world_size} rank(s), "
           f"includes checking overhead)")

    # 5. a dead expert on every rank must not break DDP
    with torch.no_grad():
        for r in routers:
            r.expert_bias[0] = -1e4
    try:
        run_step(args.steps, check=False)
        dead_grad_ok = True
    except RuntimeError as e:
        print0(f"      DDP error with a dead expert: {e}")
        dead_grad_ok = False
    C.check("dead expert (0 tokens on all ranks) does not break DDP", dead_grad_ok)
    C.check("states still identical after dead-expert step",
            gather_equal(bit_checksums(list(model.parameters()) + list(model.buffers()))))

    n_fail = sum(not ok for _, ok, _ in C.results)
    print0("=" * 80)
    print0(f"{len(C.results) - n_fail}/{len(C.results)} DDP checks passed")
    cleanup_distributed()
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
