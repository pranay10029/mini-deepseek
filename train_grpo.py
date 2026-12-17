"""
train_grpo.py — critic-free GRPO (Dr. GRPO + DAPO) on verifiable Countdown / multi-step arithmetic, from SFT.

Kaggle T4 x2:
    !torchrun --standalone --nproc_per_node=2 train_grpo.py --data_dir /kaggle/input/<data-notebook>/data \
        --init_from hf:sft --hf_repo <user>/mini-deepseek-ckpts --resume_from_hf

One GRPO step (per rank: prompts_per_step / world prompts x G completions)
 1. Rollouts: curriculum picks (task, difficulty); sample G completions per prompt with the compressed,
    weight-absorbed MLA cache + dense-expert decoding; score with the rule-based reward
    (1.0 correct + well-formed, 0.1 well-formed only, 0.0 otherwise).
 2. DAPO dynamic sampling: drop groups whose rewards are all equal, refill with fresh prompts
    (up to --max_resample_rounds); ranks keep the same number of groups (min over ranks).
 3. Advantages A = r - mean_group (Dr. GRPO; --std_normalize for the original GRPO).
 4. pi_old log-probs (and pi_ref if --beta_kl > 0) by a full forward pass (not the sampling logits).
 5. --ppo_epochs passes over the batch: clipped surrogate with clip-higher (0.2/0.28) + k3 KL, token-level
    loss normalised by the GLOBAL token count, DAPO overlong filtering (truncated completions get no gradient).
Router expert_bias stays frozen. Eval (greedy) on fixed held-out sets every --eval_every steps.
"""

from __future__ import annotations

import contextlib
import os
import random
import sys
import time

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import GRPOConfig, ModelConfig  # noqa: E402
from data.tasks import load_tokenizer, make_arith, make_countdown, reward, special_ids  # noqa: E402
from model.deepseek import DeepSeekV3Mini  # noqa: E402
from rl.grpo import (Curriculum, aggregate, group_advantages, grpo_token_loss,  # noqa: E402
                     rollout_generator_seed)
from rl.rollout import build_batch, evaluate_sets, generate, load_eval_sets  # noqa: E402
from train_sft import load_policy_init  # noqa: E402
from utils.distributed import unwrap, wrap_ddp  # noqa: E402
from utils.optim import build_optimizer  # noqa: E402
from utils.runtime import banner, parse_config  # noqa: E402
from utils.schedule import WSDScheduler  # noqa: E402
from utils.session import Session  # noqa: E402

MAKERS = {"arith": make_arith, "countdown": make_countdown}


def reward_fn():
    """The rule-based reward; GRPO_DEBUG_RANDOM_REWARD=1 (tests only) replaces it with random rewards so the
    policy-update path can be exercised with an untrained model."""
    if os.environ.get("GRPO_DEBUG_RANDOM_REWARD"):
        dbg = random.Random(int(os.environ.get("RANK", "0")))

        def rand_reward(text, p, rc=1.0, rf=0.1, rn=0.0):
            _, parsed, ok = reward(text, p, rc, rf, rn)
            return dbg.choice([rn, rf, rc]), parsed, ok
        return rand_reward
    return reward


@torch.no_grad()
def batched_logprobs(model, ids, attn, pos, mbs: int, pol) -> torch.Tensor:
    m = unwrap(model)
    was = m.training
    m.eval()
    outs = []
    for s in range(0, ids.shape[0], mbs):
        with pol.autocast():
            o = m(ids[s:s + mbs], attention_mask=attn[s:s + mbs], position_ids=pos[s:s + mbs],
                  return_token_logprobs=True)
        outs.append(o["token_logprobs"].float())
    m.train(was)
    return torch.cat(outs, dim=0)


def main(argv=None):
    tcfg = parse_config(GRPOConfig, argv, __doc__)
    S = Session(tcfg)
    dev, info, pol = S.device, S.info, S.pol
    tok = load_tokenizer(os.path.join(tcfg.data_dir, "tokenizer.json"))
    sids = special_ids(tok)
    G = tcfg.group_size

    # ---- policy ---------------------------------------------------------------------------------------
    if S.state is not None:
        mcfg = ModelConfig.from_dict(S.state["config"])
        model = DeepSeekV3Mini(mcfg).to(dev)
        model.load_state_dict(S.state["model_state_dict"])
        init_from = tcfg.init_from or S.state["train_config"].get("init_from")
    else:
        if not tcfg.init_from:
            raise SystemExit("--init_from is required (SFT checkpoint path, run name, or hf:<run>)")
        mcfg, model, _ = load_policy_init(tcfg.init_from, tcfg, dev)
        init_from = tcfg.init_from
    model.set_router_tracking(False)
    model.train()
    if tcfg.max_prompt_len + tcfg.max_new_tokens > mcfg.max_seq_len:
        raise SystemExit(f"max_prompt_len + max_new_tokens must be <= {mcfg.max_seq_len}")

    # ---- frozen reference (only if KL is used) -----------------------------------------------------------
    ref = None
    if tcfg.beta_kl > 0:
        _, ref, _ = load_policy_init(init_from, tcfg, dev)
        ref.eval().requires_grad_(False)
        if dev.type == "cuda":
            ref = ref.half()                                     # pure fp16: 0.18 GB

    opt = build_optimizer(model, tcfg, dev)
    sched = WSDScheduler(opt, tcfg.total_steps * tcfg.ppo_epochs, tcfg.warmup_steps * tcfg.ppo_epochs,
                         tcfg.decay_frac, tcfg.min_lr_ratio, tcfg.decay_shape)
    scaler = torch.amp.GradScaler(dev.type, enabled=pol.use_grad_scaler)
    step, tokens_seen, extra = S.restore(model, opt, sched, scaler)
    curriculum = Curriculum(tcfg.task_mix, tcfg.curriculum)
    if extra.get("curriculum"):
        curriculum.load_state_dict(extra["curriculum"])
    ddp = wrap_ddp(model, info, pol.amp_dtype)

    eval_small = load_eval_sets(tcfg.data_dir, limit=tcfg.eval_problems)
    eval_full = load_eval_sets(tcfg.data_dir)
    eval_questions = {p.question for ps in eval_full.values() for p in ps}
    per_rank = max(1, tcfg.prompts_per_step // info.world_size)
    log = S.start_logger({"model": mcfg.to_dict(), "train": tcfg.to_dict(), "init_from": init_from})
    S.print(banner("grpo", info, pol, f"run '{tcfg.run_name}' from {init_from}"))
    S.print(f"plan: {tcfg.total_steps} steps x {per_rank * info.world_size} prompts x G={G} | ppo_epochs "
            f"{tcfg.ppo_epochs} | eps {tcfg.eps_low}/{tcfg.eps_high} | beta {tcfg.beta_kl} | std_norm "
            f"{tcfg.std_normalize} | agg {tcfg.loss_agg} | dynamic_sampling {tcfg.dynamic_sampling} | start {step}")

    rc, rf, rn = tcfg.reward_correct, tcfg.reward_format_only, tcfg.reward_none
    score = reward_fn()
    while step < tcfg.total_steps:
        # ============================ 1-2. rollouts + dynamic sampling ============================
        t0 = time.time()
        kept, curr = [], []
        st = torch.zeros(8, dtype=torch.float64, device=dev)     # n, reward, correct, format, len, trunc, dropped, groups
        rounds = 1 + (tcfg.max_resample_rounds if tcfg.dynamic_sampling else 0)
        for rnd in range(rounds):
            need = per_rank - len(kept)
            if need <= 0:
                break
            rng = random.Random(f"grpo-{tcfg.seed}-{step}-{info.rank}-{rnd}")
            probs = []
            while len(probs) < need:
                kind, d = curriculum.sample(rng)
                p = MAKERS[kind](rng, d)
                if p.question not in eval_questions:
                    probs.append(p)
            gen = torch.Generator(device=dev).manual_seed(rollout_generator_seed(tcfg.seed, step, info.rank, rnd))
            res = generate(ddp, tok, sids, [p.prompt() for p in probs for _ in range(G)], pol, tcfg.max_new_tokens,
                           temperature=tcfg.temperature, top_p=tcfg.top_p, generator=gen,
                           max_prompt_len=tcfg.max_prompt_len)
            for gi, p in enumerate(probs):
                rows = list(range(gi * G, (gi + 1) * G))
                rs, cs = [], []
                for r_i in rows:
                    r, parsed, ok = score(res["texts"][r_i], p, rc, rf, rn)
                    rs.append(r)
                    cs.append(float(ok))
                    st += torch.tensor([1, r, ok, parsed.well_formed, len(res["completion_ids"][r_i]),
                                        not res["has_eos"][r_i], 0, 0], dtype=torch.float64, device=dev)
                curr.append((p.kind, p.difficulty, sum(cs) / G))
                st[7] += 1
                if tcfg.dynamic_sampling and max(rs) == min(rs):
                    st[6] += 1
                    continue
                kept.append({"rewards": rs, "prompt_ids": [res["prompt_ids"][i] for i in rows],
                             "completion_ids": [res["completion_ids"][i] for i in rows],
                             "has_eos": [res["has_eos"][i] for i in rows]})
        ct = curriculum.stats_tensor(curr, dev)
        S.all_reduce(ct)
        curriculum.update(ct)
        n_keep = torch.tensor([len(kept)], device=dev)
        if dist.is_initialized():
            dist.all_reduce(n_keep, op=dist.ReduceOp.MIN)
        kept = kept[: int(n_keep.item())]
        S.all_reduce(st)
        gen_time = time.time() - t0
        m = {"rollout/reward": (st[1] / st[0]).item(), "rollout/acc": (st[2] / st[0]).item(),
             "rollout/format": (st[3] / st[0]).item(), "rollout/len": (st[4] / st[0]).item(),
             "rollout/trunc_frac": (st[5] / st[0]).item(), "rollout/groups": st[7].item(),
             "rollout/dropped_groups": st[6].item(),
             "rollout/kept_groups": float(n_keep.item()) * info.world_size, "perf/gen_s": gen_time,
             "perf/gen_tok_per_s": st[4].item() / max(gen_time, 1e-9)}

        # ============================ 3-5. policy update ============================
        norm = None
        if len(kept) > 0:
            P = [x for g in kept for x in g["prompt_ids"]]
            C = [x for g in kept for x in g["completion_ids"]]
            eos = torch.tensor([x for g in kept for x in g["has_eos"]], device=dev)
            ids, attn, pos, cmask = build_batch(P, C, sids.pad, dev)
            rewards = torch.tensor([x for g in kept for x in g["rewards"]], device=dev)
            adv = group_advantages(rewards, G, tcfg.std_normalize)
            if tcfg.mask_truncated:
                cmask = cmask & eos.unsqueeze(1)
            lmask = cmask[:, 1:]
            norm = torch.tensor([float(lmask.sum()) if tcfg.loss_agg == "token" else float(ids.shape[0]),
                                 float(lmask.sum())], device=dev)
            S.all_reduce(norm)                               # [normaliser, scored tokens], same on every rank
        if norm is None or norm[1].item() == 0:              # no groups kept, or every completion truncated
            m["train/skipped"] = 1.0
        else:
            t1 = time.time()
            mbs = tcfg.grpo_micro_batch
            old_lp = batched_logprobs(ddp, ids, attn, pos, mbs, pol)
            ref_lp = batched_logprobs(ref, ids, attn, pos, mbs, pol) if ref is not None else None
            chunks = [(s, min(s + mbs, ids.shape[0])) for s in range(0, ids.shape[0], mbs)]
            agg = torch.zeros(5, device=dev)                      # loss, clip_frac, kl, ratio, approx_kl (token-weighted)
            for _ep in range(tcfg.ppo_epochs):
                for ci, (s, e) in enumerate(chunks):
                    sync = ddp.no_sync() if (info.is_distributed and ci < len(chunks) - 1) else contextlib.nullcontext()
                    with sync:
                        with pol.autocast():
                            out = ddp(ids[s:e], attention_mask=attn[s:e], position_ids=pos[s:e],
                                      return_token_logprobs=True)
                        loss_tok, ls = grpo_token_loss(out["token_logprobs"].float(), old_lp[s:e], adv[s:e], lmask[s:e],
                                                       tcfg.eps_low, tcfg.eps_high,
                                                       ref_lp[s:e] if ref_lp is not None else None,
                                                       tcfg.beta_kl, tcfg.logprob_clamp)
                        loss = aggregate(loss_tok, lmask[s:e], tcfg.loss_agg, float(norm[0].item()), info.world_size)
                        scaler.scale(loss).backward()
                    w = lmask[s:e].float().sum()
                    agg += torch.stack([loss.detach() / info.world_size, ls["clip_frac"] * w, ls["kl"] * w,
                                        ls["ratio_mean"] * w, ls["approx_kl_old"] * w])
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            S.all_reduce(agg)
            ntok = max(1.0, norm[1].item())
            ep = tcfg.ppo_epochs
            m.update({"train/loss": agg[0].item() / ep, "train/clip_frac": agg[1].item() / (ntok * ep),
                      "train/kl_ref": agg[2].item() / (ntok * ep), "train/ratio_mean": agg[3].item() / (ntok * ep),
                      "train/approx_kl_old": agg[4].item() / (ntok * ep), "train/grad_norm": float(gnorm),
                      "train/lr": sched.get_last_lr()[0], "train/adv_abs": adv.abs().mean().item(),
                      "perf/train_s": time.time() - t1})
            tokens_seen += int(norm[1].item())
        step += 1
        m.update(curriculum.summary())
        log.log(m, step, print_keys=["rollout/reward", "rollout/acc", "rollout/format", "rollout/len",
                                     "rollout/kept_groups", "train/clip_frac", "train/kl_ref", "train/grad_norm",
                                     "perf/gen_s"])

        if step % tcfg.eval_every == 0 or step == tcfg.total_steps:
            full = step == tcfg.total_steps
            log.log(evaluate_sets(ddp, tok, eval_full if full else eval_small, pol, S,
                                  max_new_tokens=tcfg.max_new_tokens), step, prefix="[eval] ")

        stop = S.should_stop(step)
        if step % tcfg.ckpt_every == 0 or step == tcfg.total_steps or stop:
            S.save(ddp, opt, sched, scaler, step, tokens_seen, mcfg,
                   extra={"curriculum": curriculum.state_dict(), "world_size": info.world_size})
        if stop:
            S.print(f"stopping early: {S.stop.reason}")
            break
    S.close()


if __name__ == "__main__":
    main()
