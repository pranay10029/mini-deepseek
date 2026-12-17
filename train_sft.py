"""
train_sft.py — supervised fine-tuning on <think>...</think>\\boxed{} reasoning data (GSM8K train, MetaMathQA,
Orca-Math, synthetic arithmetic/countdown), starting from the pretrained checkpoint.

Kaggle T4 x2:
    !torchrun --standalone --nproc_per_node=2 train_sft.py --data_dir /kaggle/input/<data-notebook>/data \
        --init_from hf:pretrain --hf_repo <user>/mini-deepseek-ckpts --resume_from_hf

* MTP modules are dropped (filter_mtp_keys), router expert_bias is frozen (no token counting / updates).
* Loss only on the assistant part: <think> ... </think>\\n\\boxed{answer}<|endoftext|> (data/loader.SFTLoader).
* Evaluation: SFT validation loss + greedy accuracy / format rate on small arith, countdown and GSM8K
  subsets (every --eval_every steps and at the end). This is the "SFT only" row of the ablation table.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ModelConfig, SFTConfig  # noqa: E402
from data.loader import SFTLoader  # noqa: E402
from data.tasks import load_tokenizer, special_ids  # noqa: E402
from model.deepseek import DeepSeekV3Mini  # noqa: E402
from model.mtp import filter_mtp_keys  # noqa: E402
from rl.rollout import evaluate_sets, load_eval_sets  # noqa: E402
from utils.checkpoint import resolve_init  # noqa: E402
from utils.distributed import wrap_ddp  # noqa: E402
from utils.optim import build_optimizer  # noqa: E402
from utils.runtime import banner, parse_config  # noqa: E402
from utils.schedule import WSDScheduler  # noqa: E402
from utils.session import Session  # noqa: E402


def load_policy_init(init_from: str, tcfg, device) -> tuple:
    """Model config (MTP off) + weights from a pretraining/SFT checkpoint."""
    path = resolve_init(init_from, tcfg.ckpt_dir, tcfg.hf_repo)
    st = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict({**st["config"], "use_mtp": False})
    model = DeepSeekV3Mini(mcfg)
    model.load_state_dict(filter_mtp_keys(st["model_state_dict"]), strict=True)
    return mcfg, model.to(device), path


@torch.no_grad()
def sft_val_loss(model, loader: SFTLoader, n_batches: int, S: Session) -> dict:
    model.eval()
    acc = torch.zeros(2, device=S.device)
    for i in range(n_batches):
        if i % S.info.world_size != S.info.rank:
            continue
        x, y = loader.collate(list(range(i * loader.B, min((i + 1) * loader.B, loader.n))))
        if x.shape[0] == 0:
            break
        x, y = x.to(S.device), y.to(S.device)
        with S.pol.autocast():
            loss = model(x, labels=y)["main_loss"]
        n = (y != -100).sum()
        acc += torch.stack([loss.float() * n, n.float()])
    S.all_reduce(acc)
    model.train()
    return {"val/sft_loss": (acc[0] / acc[1].clamp_min(1)).item()}


def main(argv=None):
    tcfg = parse_config(SFTConfig, argv, __doc__)
    S = Session(tcfg)
    dev, info, pol = S.device, S.info, S.pol
    tok = load_tokenizer(os.path.join(tcfg.data_dir, "tokenizer.json"))
    sids = special_ids(tok)

    if S.state is not None:
        mcfg = ModelConfig.from_dict(S.state["config"])
        model = DeepSeekV3Mini(mcfg).to(dev)
        model.load_state_dict(S.state["model_state_dict"])
        init_path = S.state["train_config"].get("init_from")
    else:
        if not tcfg.init_from:
            raise SystemExit("--init_from is required (pretraining checkpoint path, run name, or hf:<run>)")
        mcfg, model, init_path = load_policy_init(tcfg.init_from, tcfg, dev)
    model.set_router_tracking(False)                      # expert_bias frozen during SFT
    model.train()

    opt = build_optimizer(model, tcfg, dev)
    sched = WSDScheduler(opt, tcfg.total_steps, tcfg.warmup_steps, tcfg.decay_frac, tcfg.min_lr_ratio, tcfg.decay_shape)
    scaler = torch.amp.GradScaler(dev.type, enabled=pol.use_grad_scaler)
    step, tokens_seen, _ = S.restore(model, opt, sched, scaler)
    if tcfg.compile:
        model.compile_regions(dynamic=True)
    ddp = wrap_ddp(model, info, pol.amp_dtype)

    loader = SFTLoader(tcfg.data_dir, "train", tcfg.micro_batch_size, tcfg.grad_accum_steps, sids.pad,
                       info.rank, info.world_size, tcfg.seed, tcfg.seq_len, dev)
    val = SFTLoader(tcfg.data_dir, "val", tcfg.micro_batch_size, 1, sids.pad, 0, 1, tcfg.seed, tcfg.seq_len)
    eval_sets = load_eval_sets(tcfg.data_dir, limit=tcfg.gen_eval_problems)
    log = S.start_logger({"model": mcfg.to_dict(), "train": tcfg.to_dict(), "init_from": init_path})
    S.print(banner("sft", info, pol, f"run '{tcfg.run_name}' from {init_path}"))
    ex_per_step = tcfg.micro_batch_size * tcfg.grad_accum_steps * info.world_size
    S.print(f"plan: {tcfg.total_steps} steps x {ex_per_step} examples = "
            f"{tcfg.total_steps * ex_per_step / loader.n:.2f} epochs of {loader.n:,} | starting at step {step}")

    def gen_eval(full: bool = False) -> dict:
        sets = load_eval_sets(tcfg.data_dir) if full else eval_sets
        return evaluate_sets(model, tok, sets, pol, S, max_new_tokens=tcfg.gen_max_new_tokens)

    accum = tcfg.grad_accum_steps
    win_t, win_tok = time.time(), 0
    while step < tcfg.total_steps:
        sums = torch.zeros(2, device=dev)
        for micro in range(accum):
            x, y = loader.get_batch(step, micro)
            sync = ddp.no_sync() if (info.is_distributed and micro < accum - 1) else contextlib.nullcontext()
            with sync:
                with pol.autocast():
                    out = ddp(x, labels=y)
                scaler.scale(out["loss"] / accum).backward()
            n_tok = (y != -100).sum()
            sums += torch.stack([out["main_loss"].detach().float() / accum, n_tok.float()])
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        lr = sched.get_last_lr()[0]
        sched.step()
        step += 1
        tokens_seen += int(sums[1].item())
        win_tok += int(sums[1].item())

        if step % tcfg.log_every == 0 or step == 1:
            sums = S.all_reduce_mean(sums)
            dt = time.time() - win_t
            log.log({"train/sft_loss": sums[0].item(), "train/lr": lr, "train/grad_norm": float(gnorm),
                     "perf/loss_tokens_per_s": win_tok * info.world_size / dt,
                     "train/epoch": step * ex_per_step / loader.n}, step,
                    print_keys=["train/sft_loss", "train/lr", "train/grad_norm", "perf/loss_tokens_per_s", "train/epoch"])
            win_t, win_tok = time.time(), 0

        if step % tcfg.eval_every == 0 or step == tcfg.total_steps:
            m = sft_val_loss(model, val, tcfg.eval_batches, S)
            m.update(gen_eval(full=(step == tcfg.total_steps)))
            log.log(m, step, prefix="[eval] ")

        stop = S.should_stop(step)
        if step % tcfg.ckpt_every == 0 or step == tcfg.total_steps or stop:
            S.save(ddp, opt, sched, scaler, step, tokens_seen, mcfg)
        if stop:
            S.print(f"stopping early: {S.stop.reason}")
            break

    S.close()


if __name__ == "__main__":
    main()
