"""
utils/runtime.py — glue shared by train_pretrain.py, train_sft.py, train_grpo.py and evaluate.py.

* parse_config(cls, argv)      : every dataclass field becomes a CLI flag (bools get --x / --no-x,
                                 tuples take "a,b", Optional fields accept "none")
* build_model_config(...)      : preset ("base" | "tiny") + "k=v,k=v" overrides + vocab from the data manifest
* seed_everything / rng_state / set_rng_state
* StopFlag                     : SIGTERM/SIGINT + wall-clock budget -> save a checkpoint and exit cleanly
* banner                       : one-line environment summary
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import random
import signal
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from config import ModelConfig, detect_environment


# =============================================================================
# Dataclass -> argparse
# =============================================================================
def _default_of(f: dataclasses.Field):
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:          # type: ignore[misc]
        return f.default_factory()                              # type: ignore[misc]
    return None


def _parse_bool(s: str) -> bool:
    v = str(s).strip().lower()
    if v in ("1", "true", "yes", "y", "on"):
        return True
    if v in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"not a boolean: {s}")


def _cast(value: str, like: Any):
    if isinstance(value, str) and value.lower() == "none":
        return None
    if isinstance(like, bool):
        return _parse_bool(value)
    if isinstance(like, int) and not isinstance(like, bool):
        return int(float(value))
    if isinstance(like, float):
        return float(value)
    if isinstance(like, tuple):
        return tuple(float(x) for x in value.split(","))
    return value


def build_parser(cls, description: str = "") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(cls):
        d = _default_of(f)
        flag = f"--{f.name}"
        if isinstance(d, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=d)
        elif isinstance(d, dict):
            continue
        else:
            ap.add_argument(flag, type=str, default=None, help=f"default: {d}")
    return ap


def parse_config(cls, argv=None, description: str = ""):
    ap = build_parser(cls, description)
    ns = ap.parse_args(argv)
    cfg = cls()
    for f in dataclasses.fields(cls):
        if not hasattr(ns, f.name):
            continue
        v = getattr(ns, f.name)
        d = _default_of(f)
        if isinstance(d, bool):
            setattr(cfg, f.name, v)
        elif v is not None:
            setattr(cfg, f.name, _cast(v, d) if d is not None else (None if v.lower() == "none" else v))
    return cfg


# =============================================================================
# Model config
# =============================================================================
def apply_overrides(cfg: ModelConfig, spec: str) -> ModelConfig:
    """spec: 'ffn_type=dense,use_mtp=False' (types follow the ModelConfig defaults)."""
    if not spec:
        return cfg
    d = cfg.to_dict()
    for kv in spec.split(","):
        kv = kv.strip()
        if not kv:
            continue
        k, v = kv.split("=", 1)
        k = k.strip()
        if k not in d:
            raise ValueError(f"unknown ModelConfig field '{k}'")
        d[k] = _cast(v.strip(), d[k])
    return ModelConfig(**d)


def build_model_config(preset: str, overrides: str = "", vocab_size: Optional[int] = None) -> ModelConfig:
    if preset == "tiny":
        cfg = ModelConfig.tiny()
    elif preset == "base":
        cfg = ModelConfig()
    else:
        raise ValueError(f"unknown model preset '{preset}'")
    if vocab_size is not None:
        cfg = ModelConfig(**{**cfg.to_dict(), "vocab_size": int(vocab_size)})
    return apply_overrides(cfg, overrides)


# =============================================================================
# Reproducibility
# =============================================================================
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def set_deterministic(on: bool) -> None:
    if not on:
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def rng_state() -> Dict[str, Any]:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: Optional[Dict[str, Any]]) -> None:
    if not st:
        return
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except RuntimeError:
            pass


# =============================================================================
# Stop flag: signals + wall-clock budget
# =============================================================================
class StopFlag:
    """
    Becomes true on SIGTERM/SIGINT or when the wall-clock budget is used up, so the training loop
    can write a final checkpoint and exit cleanly before Kaggle (12 h) or Colab kills the session.
    budget_hours: -1 = auto (11.3 h on Kaggle, unlimited elsewhere), 0 = unlimited.
    """

    def __init__(self, budget_hours: float = -1.0):
        if budget_hours < 0:
            budget_hours = 11.3 if detect_environment() == "kaggle" else 0.0
        self.deadline = time.time() + budget_hours * 3600 if budget_hours > 0 else None
        self.budget_hours = budget_hours
        self.reason = ""
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, self._handler)
            except (ValueError, OSError):          # not main thread
                pass

    def _handler(self, signum, _frame):
        self.reason = f"signal {signum}"

    def should_stop(self) -> bool:
        if self.reason:
            return True
        if self.deadline is not None and time.time() >= self.deadline:
            self.reason = f"time budget {self.budget_hours:.1f} h reached"
            return True
        return False


def banner(name: str, info, pol, extra: str = "") -> str:
    gpu = torch.cuda.get_device_name(info.device) if info.device.type == "cuda" else "cpu"
    return (f"{name} | torch {torch.__version__} | {detect_environment()} | world {info.world_size} x {gpu} | "
            f"precision {pol.name}{' + GradScaler' if pol.use_grad_scaler else ''}" + (f" | {extra}" if extra else ""))
