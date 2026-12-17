"""
evaluate.py — score any checkpoint (pretrain / SFT / GRPO) for the results and ablation tables.

    python evaluate.py --ckpt checkpoints/grpo/ckpt_latest.pt --data_dir data
    python evaluate.py --ckpt hf:sft --hf_repo <user>/mini-deepseek-ckpts --data_dir data --sets gsm8k
    python evaluate.py --ckpt checkpoints/pretrain-dense/ckpt_latest.pt --data_dir data --val_loss   # ablations 1-3
    torchrun --standalone --nproc_per_node=2 evaluate.py ...     # problems split across GPUs

Outputs a table and <out_dir>/eval_<name>.json (+ per-problem completions in eval_<name>_records.jsonl).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ModelConfig, TrainConfig  # noqa: E402
from data.loader import val_loaders  # noqa: E402
from data.tasks import load_tokenizer  # noqa: E402
from model.deepseek import DeepSeekV3Mini  # noqa: E402
from model.mtp import filter_mtp_keys  # noqa: E402
from rl.rollout import evaluate_sets, load_eval_sets, save_records  # noqa: E402
from utils.checkpoint import resolve_init  # noqa: E402
from utils.distributed import cleanup_distributed, setup_distributed  # noqa: E402
from config import resolve_precision  # noqa: E402


class _S:
    """Minimal session shim for evaluate_sets (rank/world + all_reduce)."""

    def __init__(self, info):
        self.info = info

    def all_reduce(self, t):
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(t)
        return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="path | run name under --ckpt_dir | hf:<run>")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ckpt_dir", default=TrainConfig().ckpt_dir)
    ap.add_argument("--hf_repo", default=None)
    ap.add_argument("--sets", default="arith,countdown,gsm8k")
    ap.add_argument("--limit", type=int, default=0, help="problems per set (0 = all)")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--val_loss", action="store_true", help="also report per-source pretraining val loss")
    ap.add_argument("--val_batches", type=int, default=50)
    ap.add_argument("--no_gen", action="store_true", help="skip generation (val loss only)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args(argv)

    info = setup_distributed()
    pol = resolve_precision(a.precision, info.device if info.device.type == "cuda" else None)
    path = resolve_init(a.ckpt, a.ckpt_dir, a.hf_repo)
    st = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict({**st["config"], "use_mtp": False})
    model = DeepSeekV3Mini(mcfg)
    model.load_state_dict(filter_mtp_keys(st["model_state_dict"]), strict=True)
    model = model.to(info.device).eval()
    name = a.name or st.get("train_config", {}).get("run_name", "model")
    S = _S(info)
    out = {"checkpoint": path, "run_name": name, "step": st.get("step"), "tokens_seen": st.get("tokens_seen")}
    t0 = time.time()

    if a.val_loss:
        vals = val_loaders(a.data_dir, min(1024, mcfg.max_seq_len), 8, info.device)
        with torch.no_grad():
            for vname, vl in vals.items():
                acc = torch.zeros(2, device=info.device)
                for i, (x, y) in enumerate(vl.batches(a.val_batches)):
                    if i % info.world_size != info.rank:
                        continue
                    with pol.autocast():
                        loss = model(x, labels=y)["main_loss"]
                    acc += torch.stack([loss.float() * y.numel(), torch.tensor(float(y.numel()), device=info.device)])
                S.all_reduce(acc)
                out[f"val/{vname}_loss"] = (acc[0] / acc[1]).item()

    records = []
    if not a.no_gen:
        tok = load_tokenizer(os.path.join(a.data_dir, "tokenizer.json"))
        sets = load_eval_sets(a.data_dir, tuple(a.sets.split(",")), limit=a.limit or None)
        res = evaluate_sets(model, tok, sets, pol, S, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size,
                            temperature=a.temperature, return_records=True)
        records = res.pop("_records")
        out.update(res)

    if info.is_main:
        out["seconds"] = round(time.time() - t0, 1)
        out_dir = a.out_dir or os.path.dirname(path)
        os.makedirs(out_dir, exist_ok=True)
        jp = os.path.join(out_dir, f"eval_{name}.json")
        with open(jp, "w") as f:
            json.dump(out, f, indent=2)
        if records and info.world_size == 1:
            save_records(records, os.path.join(out_dir, f"eval_{name}_records.jsonl"))
        print("=" * 72)
        print(f"{name}  (step {out['step']}, {path})")
        print("-" * 72)
        for k, v in out.items():
            if k.startswith(("eval/", "val/")):
                print(f"  {k:<40s} {v:8.4f}")
        print(f"  -> {jp}")
        print("=" * 72)
    cleanup_distributed()
    return out


if __name__ == "__main__":
    main()
