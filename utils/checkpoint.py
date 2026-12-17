"""
utils/checkpoint.py — self-contained, resumable checkpoints with local rotation and optional HF Hub sync.

One .pt file holds everything needed to resume a run exactly:
    model_state_dict      (includes every router's expert_bias buffer)
    optimizer_state_dict, scaler_state_dict, scheduler_state_dict
    step, tokens_seen, config (ModelConfig dict), train_config, rng, extra (e.g. GRPO curriculum), meta
~1.1 GB for pretraining (95M params fp32 + AdamW moments).

Files (rank 0 only):  <ckpt_dir>/<run_name>/
    ckpt_step0001250.pt   rotated, newest `keep_last` kept
    ckpt_latest.pt        hard link to the newest (no extra disk), what --resume loads
    latest.json           {"step", "file", "time"}
Writes go to *.tmp then os.replace, so a session killed mid-save never leaves a truncated checkpoint.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import time
from typing import Any, Dict, Optional

import torch

from utils.distributed import unwrap
from utils.runtime import rng_state

FORMAT_VERSION = 1


def build_state(model, optimizer, scaler, scheduler, step: int, tokens_seen: int, model_cfg, train_cfg,
                extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "model_state_dict": unwrap(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "rng": rng_state(),
        "extra": extra or {},
        "meta": {"time": time.time(), "torch": torch.__version__},
    }


class CheckpointManager:
    def __init__(self, ckpt_root: str, run_name: str, keep_last: int = 2, hf_repo: Optional[str] = None,
                 is_main: bool = True):
        self.dir = os.path.join(ckpt_root, run_name)
        self.run, self.keep_last, self.is_main = run_name, keep_last, is_main
        if is_main:
            os.makedirs(self.dir, exist_ok=True)
        self.hf = None
        if hf_repo and is_main:
            from utils.hf_sync import HFSync
            self.hf = HFSync(hf_repo, run_name)

    @property
    def latest_path(self) -> str:
        return os.path.join(self.dir, "ckpt_latest.pt")

    def exists(self) -> bool:
        return os.path.exists(self.latest_path)

    def save(self, state: Dict[str, Any]) -> Optional[str]:
        if not self.is_main:
            return None
        step = state["step"]
        path = os.path.join(self.dir, f"ckpt_step{step:07d}.pt")
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)
        tmp_latest = self.latest_path + ".tmp"
        if os.path.exists(tmp_latest):
            os.remove(tmp_latest)
        try:
            os.link(path, tmp_latest)
        except OSError:
            shutil.copyfile(path, tmp_latest)
        os.replace(tmp_latest, self.latest_path)
        info = {"step": step, "file": os.path.basename(path), "time": time.time(),
                "tokens_seen": state.get("tokens_seen", 0)}
        with open(os.path.join(self.dir, "latest.json"), "w") as f:
            json.dump(info, f)
        self._rotate()
        if self.hf is not None:
            self.hf.upload_async(self.latest_path, "ckpt_latest.pt", message=f"{self.run} step {step}")
        return path

    def _rotate(self) -> None:
        files = sorted(glob.glob(os.path.join(self.dir, "ckpt_step*.pt")))
        for old in files[:-self.keep_last] if self.keep_last > 0 else []:
            try:
                os.remove(old)
            except OSError:
                pass

    def load(self, path: Optional[str] = None, map_location="cpu") -> Optional[Dict[str, Any]]:
        path = path or self.latest_path
        if not os.path.exists(path):
            return None
        return torch.load(path, map_location=map_location, weights_only=False)

    def download_from_hf(self) -> bool:
        """Rank 0: fetch <run>/ckpt_latest.pt into self.dir. Returns True if a checkpoint was found."""
        if self.hf is None:
            return False
        return self.hf.download("ckpt_latest.pt", self.dir) is not None

    def sync_file(self, local_path: str, name: str) -> None:
        if self.hf is not None and os.path.exists(local_path):
            self.hf.upload_small(local_path, name)

    def finalize(self) -> None:
        if self.hf is not None:
            self.hf.wait()


_RESOLVED: Dict[str, str] = {}          # init_from -> local path, per process (GRPO loads the init twice)


def resolve_init(init_from: str, ckpt_root: str, hf_repo: Optional[str]) -> str:
    """
    'path/to/ckpt.pt'      -> that file
    'hf:<run_name>'        -> download <run_name>/ckpt_latest.pt from hf_repo into <ckpt_root>/<run_name>/
    '<run_name>'           -> <ckpt_root>/<run_name>/ckpt_latest.pt if it exists
    DDP-safe: with torch.distributed initialised, rank 0 resolves (downloads) first while the other ranks
    wait at a barrier, then they use the same local file. Results are cached per process.
    """
    if init_from in _RESOLVED and os.path.isfile(_RESOLVED[init_from]):
        return _RESOLVED[init_from]
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        path = _resolve(init_from, ckpt_root, hf_repo) if dist.get_rank() == 0 else None
        dist.barrier()
        if path is None:
            local = os.path.join(ckpt_root, init_from[3:], "ckpt_latest.pt") if init_from.startswith("hf:") else None
            path = local if (local and os.path.isfile(local)) else _resolve(init_from, ckpt_root, hf_repo)
    else:
        path = _resolve(init_from, ckpt_root, hf_repo)
    _RESOLVED[init_from] = path
    return path


def _resolve(init_from: str, ckpt_root: str, hf_repo: Optional[str]) -> str:
    if init_from.startswith("hf:"):
        run = init_from[3:]
        if not hf_repo:
            raise ValueError("init_from=hf:... needs --hf_repo")
        from utils.hf_sync import HFSync
        p = HFSync(hf_repo, run, create=False).download("ckpt_latest.pt", os.path.join(ckpt_root, run))
        if p is None:
            raise FileNotFoundError(f"{hf_repo}/{run}/ckpt_latest.pt not found")
        return p
    if os.path.isfile(init_from):
        return init_from
    p = os.path.join(ckpt_root, init_from, "ckpt_latest.pt")
    if os.path.isfile(p):
        return p
    raise FileNotFoundError(f"cannot resolve init_from='{init_from}'")
