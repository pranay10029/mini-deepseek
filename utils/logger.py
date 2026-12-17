"""
utils/logger.py — rank-0 logging to stdout, a JSONL file next to the checkpoints, and Weights & Biases.

W&B mode "auto": online if WANDB_API_KEY is set (Kaggle secret / Colab userdata), otherwise disabled.
The W&B run id is stored in <run_dir>/wandb_id.txt so a resumed session continues the same W&B run.
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from typing import Any, Dict, Iterable, Optional


class Logger:
    def __init__(self, run_dir: str, is_main: bool, project: Optional[str], run_name: str,
                 config: Dict[str, Any], mode: str = "auto"):
        self.is_main = is_main
        self.wb = None
        self.t0 = time.time()
        if not is_main:
            return
        os.makedirs(run_dir, exist_ok=True)
        self.jsonl_path = os.path.join(run_dir, "log.jsonl")
        self.f = open(self.jsonl_path, "a")
        if mode == "auto":
            mode = "online" if os.environ.get("WANDB_API_KEY") else "disabled"
        if project and mode != "disabled":
            try:
                import wandb
                id_file = os.path.join(run_dir, "wandb_id.txt")
                run_id = open(id_file).read().strip() if os.path.exists(id_file) else uuid.uuid4().hex[:12]
                with open(id_file, "w") as fh:
                    fh.write(run_id)
                self.wb = wandb.init(project=project, name=run_name, id=run_id, resume="allow",
                                     config=config, mode=mode)
            except Exception as e:                                   # pragma: no cover
                print(f"[logger] W&B disabled ({type(e).__name__}: {e})", flush=True)
                self.wb = None

    def log(self, metrics: Dict[str, Any], step: int, print_keys: Optional[Iterable[str]] = None,
            prefix: str = "") -> None:
        if not self.is_main:
            return
        clean = {k: (float(v) if hasattr(v, "__float__") else v) for k, v in metrics.items()}
        rec = {"step": step, "time": round(time.time() - self.t0, 1), **clean}
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        if self.wb is not None:
            self.wb.log(clean, step=step)
        keys = list(print_keys) if print_keys is not None else list(clean)
        parts = []
        for k in keys:
            if k not in clean:
                continue
            v = clean[k]
            if isinstance(v, float):
                parts.append(f"{k.split('/')[-1]} {v:.4g}" if (abs(v) < 1e4 or math.isnan(v)) else f"{k.split('/')[-1]} {v:,.0f}")
            else:
                parts.append(f"{k.split('/')[-1]} {v}")
        print(f"{prefix}step {step:>6d} | " + " | ".join(parts), flush=True)

    def print(self, *args) -> None:
        if self.is_main:
            print(*args, flush=True)

    def finish(self) -> None:
        if not self.is_main:
            return
        self.f.close()
        if self.wb is not None:
            self.wb.finish()
