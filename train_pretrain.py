"""
train_pretrain.py — DDP pretraining of Mini DeepSeek-V3 (MLA + DeepSeekMoE + MTP) on the uint16 shards.

Kaggle T4 x2 (fp16 + GradScaler auto-selected):
    !torchrun --standalone --nproc_per_node=2 train_pretrain.py \
        --data_dir /kaggle/input/<data-notebook>/data --ckpt_dir /kaggle/working/checkpoints \
        --hf_repo <user>/mini-deepseek-ckpts --resume_from_hf
Colab A100/L4 (bf16 auto-selected), single GPU — keep tokens/step identical by doubling accumulation:
    !python train_pretrain.py --data_dir /content/data --grad_accum_steps 20 --hf_repo ... --resume_from_hf
Ablations (same flags + a different --run_name):
    --model ffn_type=dense          dense iso-active baseline        (row 1)
    --model balance_mode=aux_loss   classic auxiliary balance loss   (row 2)
    --model use_mtp=False           no multi-token prediction        (row 3)
    --total_tokens 5e8              shorter budget for ablation runs

Each optimizer step:  accum micro-batches (no_sync on all but the last) -> unscale -> clip -> step ->
WSD schedule -> expert-bias update with counts all-reduced over ranks (gamma annealed to 0 over the
final 15%). The data for a step is a pure function of the step number (data/loader.py), so a resumed run
sees exactly the batches it would have seen. Checkpoints every --ckpt_every steps, on SIGTERM, and when
the Kaggle time budget (11.3 h) runs out; with --hf_repo each checkpoint is also pushed to the Hub.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ModelConfig, PretrainConfig, count_parameters  # noqa: E402
from data.loader import PretrainLoader, read_manifest, val_loaders  # noqa: E402
from model.deepseek import DeepSeekV3Mini  # noqa: E402
from model.moe import gamma_schedule  # noqa: E402
from utils.distributed import wrap_ddp  # noqa: E402
from utils.optim import build_optimizer, param_count_by_kind  # noqa: E402
from utils.runtime import banner, build_model_config, parse_config  # noqa: E402
from utils.schedule import WSDScheduler, mtp_lambda  # noqa: E402
from utils.session import Session  # noqa: E402


@torch.no_grad()
def evaluate_val(model, vals, n_batches: int, S: Session) -> dict:
    """Per-source validation loss; batches are split across ranks and the sums all-reduced."""
    model.eval()
    out = {}
    for name, vl in vals.items():
        acc = torch.zeros(2, device=S.device)
        for i, (x, y) in enumerate(vl.batches(n_batches)):
            if i % S.info.world_size != S.info.rank:
                continue
            with S.pol.autocast():
                loss = model(x, labels=y)["main_loss"]
            acc += torch.stack([loss.float() * y.numel(), torch.tensor(float(y.numel()), device=S.device)])
        S.all_reduce(acc)
        if acc[1] > 0:
            v = (acc[0] / acc[1]).item()
            out[f"val/{name}_loss"] = v
            out[f"val/{name}_ppl"] = math.exp(min(v, 20))
    if out:
        losses = [v for k, v in out.items() if k.endswith("_loss")]
        out["val/mean_loss"] = sum(losses) / len(losses)
    model.train()
    return out


def main(argv=None):
    tcfg = parse_config(PretrainConfig, argv, __doc__)
    S = Session(tcfg)
    dev, info, pol = S.device, S.info, S.pol
    man = read_manifest(tcfg.data_dir)
    vocab = man["tokenizer"]["vocab_size"]

    # ---- model --------------------------------------------------------------------------------
    if S.state is not None:
        mcfg = ModelConfig.from_dict(S.state["config"])
    else:
        mcfg = build_model_config(tcfg.model_preset, tcfg.model, vocab)
    assert mcfg.vocab_size == vocab, f"model vocab {mcfg.vocab_size} != tokenizer vocab {vocab}"
    assert tcfg.seq_len <= mcfg.max_seq_len
    model = DeepSeekV3Mini(mcfg).to(dev)
    if S.state is not None:
        model.load_state_dict(S.state["model_state_dict"])
    model.train()

    # ---- steps ---------------------------------------------------------------------------------------
    tokens_per_step = info.world_size * tcfg.micro_batch_size * tcfg.grad_accum_steps * tcfg.seq_len
    total_steps = math.ceil(tcfg.total_tokens / tokens_per_step) if tcfg.total_tokens > 0 else tcfg.total_steps
    if S.state is not None:
        prev = S.state["train_config"]
        prev_tps = prev["micro_batch_size"] * prev["grad_accum_steps"] * prev["seq_len"]
        cur_tps = tcfg.micro_batch_size * tcfg.grad_accum_steps * tcfg.seq_len * info.world_size
        if "world_size" in S.state.get("extra", {}):
            prev_tps *= S.state["extra"]["world_size"]
            if prev_tps != cur_tps:
                S.print(f"WARNING: tokens/step changed ({prev_tps} -> {cur_tps}); data order and schedule "
                        f"differ from the original run. Keep world*accum*micro_bs*seq_len constant for exact resume.")

    # ---- optimizer / schedule / scaler -------------------------------------------------------------
    opt = build_optimizer(model, tcfg, dev)
    sched = WSDScheduler(opt, total_steps, tcfg.warmup_steps, tcfg.decay_frac, tcfg.min_lr_ratio, tcfg.decay_shape)
    scaler = torch.amp.GradScaler(dev.type, enabled=pol.use_grad_scaler)
    step, tokens_seen, _extra = S.restore(model, opt, sched, scaler)

    if tcfg.compile:
        n = model.compile_regions()
        S.print(f"torch.compile: {n} regions (first step compiles, ~30-60 s)")
    ddp = wrap_ddp(model, info, pol.amp_dtype)

    loader = PretrainLoader(tcfg.data_dir, tcfg.seq_len, tcfg.micro_batch_size, tcfg.grad_accum_steps,
                            info.rank, info.world_size, tcfg.seed, dev)
    vals = val_loaders(tcfg.data_dir, tcfg.seq_len, tcfg.micro_batch_size, dev)

    pc = count_parameters(mcfg)
    log = S.start_logger({"model": mcfg.to_dict(), "train": tcfg.to_dict(), "world_size": info.world_size,
                          "total_steps": total_steps, "tokens_per_step": tokens_per_step})
    S.print(banner("pretrain", info, pol, f"run '{tcfg.run_name}'"))
    S.print(f"model: {pc['total_with_mtp'] / 1e6:.2f}M params ({pc['active'] / 1e6:.2f}M active) | "
            f"ffn={mcfg.ffn_type} balance={mcfg.balance_mode} mtp={mcfg.use_mtp} | optimizer {tcfg.optimizer} "
            f"{param_count_by_kind(opt) if tcfg.optimizer == 'muon' else ''}")
    S.print(f"plan: {total_steps} steps x {tokens_per_step:,} tokens = {total_steps * tokens_per_step / 1e9:.2f}B "
            f"tokens ({loader.n_blocks:,} blocks/epoch, {total_steps * tokens_per_step / (loader.n_blocks * (tcfg.seq_len + 1)):.2f} epochs) "
            f"| starting at step {step}")

    # ---- loop ------------------------------------------------------------------------------------------
    accum = tcfg.grad_accum_steps
    win_t, win_tokens = time.time(), 0
    while step < total_steps:
        lam = mtp_lambda(step, total_steps, mcfg.mtp_lambda_start, mcfg.mtp_lambda_end,
                         tcfg.mtp_switch_frac) if mcfg.use_mtp else 0.0
        sums = torch.zeros(4, device=dev)                        # loss, main, mtp, aux
        for micro in range(accum):
            x, y = loader.get_batch(step, micro)
            sync = ddp.no_sync() if (info.is_distributed and micro < accum - 1) else contextlib.nullcontext()
            with sync:
                with pol.autocast():
                    out = ddp(x, labels=y, mtp_lambda=lam)
                scaler.scale(out["loss"] / accum).backward()
            z = torch.zeros((), device=dev)
            sums += torch.stack([out["loss"].detach().float(), out["main_loss"].detach().float(),
                                 (out["mtp_loss"] if out["mtp_loss"] is not None else z).detach().float(),
                                 (out["aux_loss"] if out["aux_loss"] is not None else z).detach().float()]) / accum
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        lr = sched.get_last_lr()[0]
        sched.step()
        gamma = gamma_schedule(step, total_steps, mcfg.bias_update_speed, mcfg.bias_anneal_frac)
        moe = model.update_router_biases(gamma)
        step += 1
        tokens_seen += tokens_per_step
        win_tokens += tokens_per_step

        if step % tcfg.log_every == 0 or step == 1:
            sums = S.all_reduce_mean(sums)
            dt = time.time() - win_t
            m = {"train/loss": sums[0].item(), "train/main_loss": sums[1].item(), "train/mtp_loss": sums[2].item(),
                 "train/aux_loss": sums[3].item(), "train/lr": lr, "train/grad_norm": float(gnorm),
                 "train/mtp_lambda": lam, "train/tokens_B": tokens_seen / 1e9, "perf/tok_per_s": win_tokens / dt,
                 "perf/tok_per_s_per_gpu": win_tokens / dt / info.world_size,
                 "train/grad_scale": scaler.get_scale() if scaler.is_enabled() else 1.0,
                 "train/epoch": loader.epoch_of(step)}
            for k in ("moe/maxvio_mean", "moe/maxvio_max", "moe/bias_abs_mean", "moe/bias_range", "moe/gamma",
                      "moe/dead_experts"):
                if k in moe:
                    m[k] = moe[k]
            m.update({k: v for k, v in moe.items() if k.startswith("moe/maxvio_layer")})
            eta_h = (total_steps - step) * dt / max(1, win_tokens / tokens_per_step) / 3600
            m["perf/eta_hours"] = eta_h
            log.log(m, step, print_keys=["train/loss", "train/main_loss", "train/mtp_loss", "train/lr",
                                         "train/grad_norm", "moe/maxvio_mean", "perf/tok_per_s", "perf/eta_hours"])
            win_t, win_tokens = time.time(), 0

        if step % tcfg.eval_every == 0 or step == total_steps:
            log.log(evaluate_val(model, vals, tcfg.eval_batches, S), step, prefix="[eval] ")

        stop = S.should_stop(step)
        if step % tcfg.ckpt_every == 0 or step == total_steps or stop:
            S.save(ddp, opt, sched, scaler, step, tokens_seen, mcfg, extra={"world_size": info.world_size})
        if stop:
            S.print(f"stopping early: {S.stop.reason} (resume with --resume / --resume_from_hf)")
            break

    S.print(f"done: step {step}/{total_steps}, {tokens_seen / 1e9:.3f}B tokens")
    S.close()


if __name__ == "__main__":
    main()
