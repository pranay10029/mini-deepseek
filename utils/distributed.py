"""
utils/distributed.py — DDP helpers shared by all training scripts and tests.

Works both under `torchrun --standalone --nproc_per_node=2 script.py` (NCCL on GPU, gloo on CPU)
and as a plain `python script.py` single process (no process group is created).

If NCCL hangs at the first all_reduce on Kaggle T4 x2, set NCCL_P2P_DISABLE=1 before launching:
    !NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 train_pretrain.py ...
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1


def setup_distributed(timeout_minutes: int = 30) -> DistInfo:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world > 1 and not dist.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        kwargs = dict(backend=backend, timeout=timedelta(minutes=timeout_minutes))
        if backend == "nccl":
            kwargs["device_id"] = device          # binds the communicator; avoids rank/device mismatch hangs
        try:
            dist.init_process_group(**kwargs)
        except TypeError:                         # older torch without device_id
            kwargs.pop("device_id", None)
            dist.init_process_group(**kwargs)
    return DistInfo(rank, local_rank, world, device)


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        t = t.clone()
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= dist.get_world_size()
    return t


def print0(*args, **kwargs) -> None:
    if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
        print(*args, **kwargs, flush=True)


def wrap_ddp(model: torch.nn.Module, info: DistInfo, amp_dtype: Optional[torch.dtype] = None,
             compress_grads: bool = True) -> torch.nn.Module:
    """
    * broadcast_buffers=False : expert_bias is kept identical by the all-reduced bias update, so
      re-broadcasting it every forward is wasted PCIe traffic.
    * find_unused_parameters=False : safe because every routed expert runs every step (moe.py).
    * fp16 / bf16 gradient compression halves all-reduce traffic over PCIe (T4 x2 has no NVLink).
    """
    if not info.is_distributed:
        return model
    import inspect
    ddp_params = inspect.signature(DDP.__init__).parameters
    # newer torch renamed broadcast_buffers -> forward_sync_buffers (buffers are still synced at init)
    no_buffer_sync = ({"forward_sync_buffers": False} if "forward_sync_buffers" in ddp_params
                      else {"broadcast_buffers": False})
    ddp = DDP(model,
              device_ids=[info.local_rank] if info.device.type == "cuda" else None,
              find_unused_parameters=False,
              gradient_as_bucket_view=True,
              **no_buffer_sync)
    if compress_grads and info.device.type == "cuda":
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        hook = (default_hooks.bf16_compress_hook if amp_dtype == torch.bfloat16
                else default_hooks.fp16_compress_hook)
        ddp.register_comm_hook(state=None, hook=hook)
    return ddp


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """Strip DDP and torch.compile wrappers."""
    while True:
        if isinstance(model, DDP):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            return model
