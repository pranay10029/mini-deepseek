"""
utils/session.py — the boilerplate every training script shares, in one place.

    S = Session(tcfg)                      # DDP init, precision, seeds, checkpoint manager, stop flag
    S.state                                # resumed checkpoint dict (or None); fetched from HF first if asked
    step, tokens, extra = S.restore(model, opt, sched, scaler)
    S.start_logger(config)                 # rank-0 JSONL + W&B
    if S.should_stop(step): ...            # signal / time budget / stop_after_steps, agreed by all ranks
    S.save(model, opt, sched, scaler, step, tokens, model_cfg, extra)
    S.close()

Resume rules: --resume loads <ckpt_dir>/<run_name>/ckpt_latest.pt if present (a fresh start otherwise);
--resume_from_hf first downloads <run_name>/ckpt_latest.pt from --hf_repo when no local copy exists
(rank 0 downloads, the other ranks wait at a barrier, then every rank loads the same file).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist

from config import resolve_precision
from utils.checkpoint import CheckpointManager, build_state
from utils.distributed import barrier, cleanup_distributed, setup_distributed
from utils.logger import Logger
from utils.runtime import StopFlag, seed_everything, set_deterministic, set_rng_state


class Session:
    def __init__(self, tcfg):
        self.tcfg = tcfg
        self.info = setup_distributed()
        set_deterministic(tcfg.deterministic)
        seed_everything(tcfg.seed + self.info.rank)
        self.device = self.info.device
        self.pol = resolve_precision(tcfg.precision, self.device if self.device.type == "cuda" else None)
        self.ckpt = CheckpointManager(tcfg.ckpt_dir, tcfg.run_name, tcfg.keep_last, tcfg.hf_repo, self.info.is_main)
        self.stop = StopFlag(tcfg.time_budget_hours)
        self.logger: Optional[Logger] = None
        self.session_start_step = 0
        self.state = self._load_resume_state()

    # ------------------------------------------------------------------------------------------
    @property
    def is_main(self) -> bool:
        return self.info.is_main

    def print(self, *a) -> None:
        if self.is_main:
            print(*a, flush=True)

    def _load_resume_state(self) -> Optional[Dict[str, Any]]:
        t = self.tcfg
        if t.resume_from_hf and self.is_main and not self.ckpt.exists():
            found = self.ckpt.download_from_hf()
            print(f"[session] HF resume: {'downloaded' if found else 'no remote checkpoint, starting fresh'}", flush=True)
        barrier()
        if not (t.resume or t.resume_from_hf):
            return None
        st = self.ckpt.load(map_location="cpu")
        if st is not None:
            self.print(f"[session] resuming {self.ckpt.latest_path} at step {st['step']} "
                       f"({st.get('tokens_seen', 0) / 1e9:.3f}B tokens)")
        else:
            self.print(f"[session] --resume set but no checkpoint in {self.ckpt.dir}; starting fresh")
        return st

    def restore(self, model, optimizer, scheduler, scaler) -> Tuple[int, int, Dict[str, Any]]:
        st = self.state
        if st is None:
            return 0, 0, {}
        if optimizer is not None and st.get("optimizer_state_dict"):
            optimizer.load_state_dict(st["optimizer_state_dict"])
        if scheduler is not None and st.get("scheduler_state_dict"):
            scheduler.load_state_dict(st["scheduler_state_dict"])
        if scaler is not None and st.get("scaler_state_dict") and scaler.is_enabled():
            try:
                scaler.load_state_dict(st["scaler_state_dict"])
            except Exception:                    # e.g. fp32/bf16 checkpoint -> fp16 run
                pass
        if self.is_main:
            set_rng_state(st.get("rng"))
        self.session_start_step = int(st["step"])
        return int(st["step"]), int(st.get("tokens_seen", 0)), st.get("extra", {}) or {}

    def start_logger(self, config: Dict[str, Any]) -> Logger:
        t = self.tcfg
        self.logger = Logger(self.ckpt.dir, self.is_main, t.wandb_project, t.run_name, config, t.wandb_mode)
        return self.logger

    # ------------------------------------------------------------------------------------------
    def all_reduce(self, t: torch.Tensor, op=None) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(t, op=op or dist.ReduceOp.SUM)
        return t

    def all_reduce_mean(self, t: torch.Tensor) -> torch.Tensor:
        t = self.all_reduce(t.clone())
        return t / self.info.world_size

    def should_stop(self, step: int) -> bool:
        local = self.stop.should_stop()
        n = self.tcfg.stop_after_steps
        if n > 0 and step - self.session_start_step >= n:
            local = True
            self.stop.reason = self.stop.reason or f"stop_after_steps={n}"
        flag = torch.tensor([1.0 if local else 0.0], device=self.device)
        self.all_reduce(flag, op=dist.ReduceOp.MAX if dist.is_initialized() else None)
        return bool(flag.item() > 0)

    def save(self, model, optimizer, scheduler, scaler, step: int, tokens_seen: int, model_cfg,
             extra: Optional[Dict[str, Any]] = None) -> None:
        if self.is_main:
            state = build_state(model, optimizer, scaler, scheduler, step, tokens_seen, model_cfg, self.tcfg, extra)
            path = self.ckpt.save(state)
            del state
            if self.logger is not None and hasattr(self.logger, "jsonl_path"):
                self.ckpt.sync_file(self.logger.jsonl_path, "log.jsonl")
            print(f"[session] saved {path}", flush=True)
        barrier()

    def close(self) -> None:
        self.ckpt.finalize()
        if self.logger is not None:
            self.logger.finish()
        cleanup_distributed()
