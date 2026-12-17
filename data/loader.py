"""
data/loader.py — deterministic, resumable data loading for pretraining and SFT.

Pretraining (PretrainLoader)
----------------------------
The uint16 train shards are cut into non-overlapping blocks of seq_len+1 tokens (tokens left over at a
shard's end are skipped, so no window ever crosses a shard). Every epoch uses a fresh seeded permutation
of all blocks, and the block for a given

        (step, micro, rank, row)  ->  global index g = ((step * accum + micro) * world + rank) * B + row
                                  ->  block perm_epoch[g mod n_blocks],  epoch = g // n_blocks

is a pure function of those integers. Consequences:
* resuming needs ONLY the optimizer step (the checkpoint's `step`) -> bit-identical data after resume
* ranks read disjoint blocks; every block is seen exactly once per epoch (no replacement)
* random access, so documents from all sources are mixed regardless of their order in the shards

Validation (ValLoader): first `n_blocks` blocks of one val file (per source), fixed order.

SFT (SFTLoader)
---------------
Examples are stored as one uint16 token array + [n, 3] int64 index (start, length, prompt_len). Same
(step, micro, rank) -> example mapping, right-padded per micro-batch, labels = -100 on the prompt and on
padding, so the loss covers only the assistant's <think>...</think>\\boxed{}<|endoftext|> part.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

IGNORE_INDEX = -100


def read_manifest(data_dir: str) -> Dict:
    with open(os.path.join(data_dir, "manifest.json")) as f:
        return json.load(f)


class _Blocks:
    """Maps a global block id to (memmap, offset) across shards of different lengths."""

    def __init__(self, paths: List[str], lengths: List[int], block: int):
        self.maps, counts = [], []
        for p, n in zip(paths, lengths):
            self.maps.append(np.memmap(p, dtype=np.uint16, mode="r", shape=(n,)))
            counts.append(n // block)
        self.block = block
        self.cum = np.cumsum([0] + counts)
        self.n_blocks = int(self.cum[-1])
        if self.n_blocks == 0:
            raise ValueError("dataset is smaller than one block")

    def get(self, bid: int) -> np.ndarray:
        s = int(np.searchsorted(self.cum, bid, side="right") - 1)
        off = (bid - int(self.cum[s])) * self.block
        return self.maps[s][off:off + self.block]


class PretrainLoader:
    def __init__(self, data_dir: str, seq_len: int, micro_batch: int, grad_accum: int,
                 rank: int = 0, world_size: int = 1, seed: int = 1337, device: Optional[torch.device] = None):
        man = read_manifest(data_dir)
        shards = man["pretrain"]["train_shards"]
        self.blocks = _Blocks([os.path.join(data_dir, s["file"]) for s in shards],
                              [s["tokens"] for s in shards], seq_len + 1)
        self.seq_len, self.B, self.accum = seq_len, micro_batch, grad_accum
        self.rank, self.world, self.seed = rank, world_size, seed
        self.device = device or torch.device("cpu")
        self._perm_epoch, self._perm = -1, None
        self.vocab_size = man["tokenizer"]["vocab_size"]

    @property
    def n_blocks(self) -> int:
        return self.blocks.n_blocks

    @property
    def tokens_per_step(self) -> int:
        return self.B * self.seq_len * self.accum * self.world

    def _perm_for(self, epoch: int) -> np.ndarray:
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.n_blocks)
            self._perm_epoch = epoch
        return self._perm

    def block_ids(self, step: int, micro: int) -> List[int]:
        base = ((step * self.accum + micro) * self.world + self.rank) * self.B
        out = []
        for g in range(base, base + self.B):
            out.append(int(self._perm_for(g // self.n_blocks)[g % self.n_blocks]))
        return out

    def epoch_of(self, step: int) -> float:
        return (step * self.accum * self.world * self.B) / self.n_blocks

    def get_batch(self, step: int, micro: int) -> Tuple[torch.Tensor, torch.Tensor]:
        arr = np.stack([self.blocks.get(b) for b in self.block_ids(step, micro)]).astype(np.int64)
        t = torch.from_numpy(arr)
        if self.device.type == "cuda":
            t = t.pin_memory().to(self.device, non_blocking=True)
        return t[:, :-1], t[:, 1:]


class ValLoader:
    """Fixed, ordered validation batches from one val file (e.g. per source)."""

    def __init__(self, path: str, tokens: int, seq_len: int, micro_batch: int, device=None):
        self.blocks = _Blocks([path], [tokens], seq_len + 1)
        self.B, self.device = micro_batch, device or torch.device("cpu")

    def batches(self, n_batches: int):
        n = min(n_batches, self.blocks.n_blocks // self.B)
        for i in range(n):
            arr = np.stack([self.blocks.get(i * self.B + r) for r in range(self.B)]).astype(np.int64)
            t = torch.from_numpy(arr).to(self.device, non_blocking=True)
            yield t[:, :-1], t[:, 1:]


def val_loaders(data_dir: str, seq_len: int, micro_batch: int, device=None) -> Dict[str, ValLoader]:
    man = read_manifest(data_dir)
    return {name: ValLoader(os.path.join(data_dir, v["file"]), v["tokens"], seq_len, micro_batch, device)
            for name, v in man["pretrain"]["val"].items() if v["tokens"] > seq_len + 1}


class SFTLoader:
    def __init__(self, data_dir: str, split: str, micro_batch: int, grad_accum: int, pad_id: int,
                 rank: int = 0, world_size: int = 1, seed: int = 1337, max_len: int = 1024,
                 device: Optional[torch.device] = None):
        man = read_manifest(data_dir)["sft"][split]
        self.ids = np.memmap(os.path.join(data_dir, man["tokens_file"]), dtype=np.uint16, mode="r",
                             shape=(man["tokens"],))
        self.index = np.load(os.path.join(data_dir, man["index_file"]))      # [n, 3] start, len, prompt_len
        self.n = len(self.index)
        self.B, self.accum, self.rank, self.world, self.seed = micro_batch, grad_accum, rank, world_size, seed
        self.pad_id, self.max_len = pad_id, max_len
        self.device = device or torch.device("cpu")
        self._perm_epoch, self._perm = -1, None

    def _perm_for(self, epoch: int) -> np.ndarray:
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng([self.seed, 7, epoch]).permutation(self.n)
            self._perm_epoch = epoch
        return self._perm

    def example_ids(self, step: int, micro: int) -> List[int]:
        base = ((step * self.accum + micro) * self.world + self.rank) * self.B
        return [int(self._perm_for(g // self.n)[g % self.n]) for g in range(base, base + self.B)]

    def collate(self, ex_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs = []
        for i in ex_ids:
            start, length, plen = (int(v) for v in self.index[i])
            seqs.append((np.asarray(self.ids[start:start + length], dtype=np.int64)[: self.max_len + 1], plen))
        T = max(len(s) for s, _ in seqs) - 1
        x = np.full((len(seqs), T), self.pad_id, dtype=np.int64)
        y = np.full((len(seqs), T), IGNORE_INDEX, dtype=np.int64)
        for r, (s, plen) in enumerate(seqs):
            n = len(s) - 1
            x[r, :n] = s[:-1]
            y[r, :n] = s[1:]
            y[r, : max(0, plen - 1)] = IGNORE_INDEX          # targets inside the prompt
        xt, yt = torch.from_numpy(x), torch.from_numpy(y)
        if self.device.type == "cuda":
            xt, yt = xt.pin_memory().to(self.device, non_blocking=True), yt.pin_memory().to(self.device, non_blocking=True)
        return xt, yt

    def get_batch(self, step: int, micro: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.collate(self.example_ids(step, micro))
