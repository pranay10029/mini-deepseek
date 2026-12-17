"""
rl/rollout.py — prompt encoding, batched generation, scoring and evaluation (shared by SFT, GRPO, evaluate.py).

Sequence layout used everywhere after generation (one row per completion):
    [pad ... pad | prompt tokens | completion tokens ... <|endoftext|> | pad ... pad]
     <- left-padded prompt region -> <-------- right-padded completion region ------->
attention_mask marks real tokens; position_ids = cumsum(attention_mask) - 1, exactly as during generation,
so recomputed log-probs line up with the sampled tokens. completion_mask marks the tokens that are scored.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import torch

from data.tasks import Problem, reward
from utils.distributed import unwrap


def encode_prompts(tok, prompts: Sequence[str], pad_id: int, device, max_len: Optional[int] = None):
    encs = [e.ids for e in tok.encode_batch(list(prompts))]
    if max_len:
        encs = [ids[-max_len:] for ids in encs]
    P = max(len(ids) for ids in encs)
    ids = torch.full((len(encs), P), pad_id, dtype=torch.long)
    mask = torch.zeros((len(encs), P), dtype=torch.bool)
    for b, e in enumerate(encs):
        ids[b, P - len(e):] = torch.tensor(e, dtype=torch.long)
        mask[b, P - len(e):] = True
    return ids.to(device), mask.to(device)


@torch.no_grad()
def generate(model, tok, sids, prompts: Sequence[str], pol, max_new_tokens: int, temperature: float = 0.0,
             top_p: float = 1.0, generator: Optional[torch.Generator] = None, max_prompt_len: Optional[int] = None,
             batch_size: Optional[int] = None) -> Dict:
    """Returns per-row prompt/completion token lists, decoded completion texts and EOS flags."""
    m = unwrap(model)
    dev = next(m.parameters()).device
    rows = {"prompt_ids": [], "completion_ids": [], "texts": [], "has_eos": []}
    bs = batch_size or len(prompts)
    for s in range(0, len(prompts), bs):
        chunk = prompts[s:s + bs]
        ids, mask = encode_prompts(tok, chunk, sids.pad, dev, max_prompt_len)
        P = ids.shape[1]
        with pol.autocast():
            out = m.generate(ids, attention_mask=mask, max_new_tokens=max_new_tokens, temperature=temperature,
                             top_p=top_p, eos_token_id=sids.eos, pad_token_id=sids.pad, absorb=True,
                             generator=generator)
        gen = out[:, P:].tolist()
        for b in range(len(chunk)):
            g = gen[b]
            if sids.eos in g:
                g = g[: g.index(sids.eos) + 1]
                eos = True
            else:
                eos = False
            rows["prompt_ids"].append(ids[b][mask[b]].tolist())
            rows["completion_ids"].append(g)
            rows["texts"].append(tok.decode(g, skip_special_tokens=False))
            rows["has_eos"].append(eos)
    return rows


def build_batch(prompt_ids: List[List[int]], completion_ids: List[List[int]], pad_id: int, device):
    """Left-pad prompts, right-pad completions -> ids, attention_mask, position_ids, completion_mask."""
    P = max(len(p) for p in prompt_ids)
    C = max(1, max(len(c) for c in completion_ids))
    N = len(prompt_ids)
    ids = torch.full((N, P + C), pad_id, dtype=torch.long)
    attn = torch.zeros((N, P + C), dtype=torch.bool)
    cmask = torch.zeros((N, P + C), dtype=torch.bool)
    for b, (p, c) in enumerate(zip(prompt_ids, completion_ids)):
        ids[b, P - len(p):P] = torch.tensor(p, dtype=torch.long)
        attn[b, P - len(p):P] = True
        if c:
            ids[b, P:P + len(c)] = torch.tensor(c, dtype=torch.long)
            attn[b, P:P + len(c)] = True
            cmask[b, P:P + len(c)] = True
    pos = (attn.long().cumsum(-1) - 1).clamp_min(0)
    return ids.to(device), attn.to(device), pos.to(device), cmask.to(device)


# =============================================================================
# Evaluation
# =============================================================================
def load_eval_sets(data_dir: str, names=("arith", "countdown", "gsm8k"), limit: Optional[int] = None) -> Dict[str, List[Problem]]:
    """limit: take an evenly spaced subset (keeps all difficulty levels represented)."""
    out = {}
    for n in names:
        p = os.path.join(data_dir, f"eval_{n}.jsonl")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            probs = [Problem.from_json(line) for line in f if line.strip()]
        if limit and limit < len(probs):
            stride = len(probs) / limit
            probs = [probs[int(i * stride)] for i in range(limit)]
        out[n] = probs
    return out


@torch.no_grad()
def evaluate_sets(model, tok, sets: Dict[str, List[Problem]], pol, session=None, max_new_tokens: int = 512,
                  batch_size: int = 64, temperature: float = 0.0, return_records: bool = False) -> Dict:
    """Greedy accuracy / format rate / length per set and per difficulty; problems split across DDP ranks."""
    from data.tasks import special_ids
    sids = special_ids(tok)
    rank = session.info.rank if session else 0
    world = session.info.world_size if session else 1
    dev = next(unwrap(model).parameters()).device
    metrics, records = {}, []
    for name, probs in sets.items():
        mine = [(i, p) for i, p in enumerate(probs) if i % world == rank]
        stats = defaultdict(float)
        if mine:
            res = generate(model, tok, sids, [p.prompt() for _, p in mine], pol, max_new_tokens,
                           temperature=temperature, batch_size=batch_size)
            for (i, p), text, comp in zip(mine, res["texts"], res["completion_ids"]):
                r, parsed, ok = reward(text, p)
                d = p.difficulty
                stats["n"] += 1
                stats["correct"] += ok
                stats["format"] += parsed.well_formed
                stats["length"] += len(comp)
                if d:
                    stats[f"n_d{d}"] += 1
                    stats[f"correct_d{d}"] += ok
                if return_records:
                    records.append({"set": name, "idx": i, "difficulty": d, "question": p.question,
                                    "gold": p.answer, "pred": parsed.answer, "correct": bool(ok),
                                    "format_ok": parsed.well_formed, "completion": text})
        keys = ["n", "correct", "format", "length"] + [f"{a}_d{d}" for d in range(1, 6) for a in ("n", "correct")]
        t = torch.tensor([stats[k] for k in keys], dtype=torch.float64, device=dev)
        if session is not None:
            session.all_reduce(t)
        v = dict(zip(keys, t.tolist()))
        if v["n"] == 0:
            continue
        metrics[f"eval/{name}_acc"] = v["correct"] / v["n"]
        metrics[f"eval/{name}_format"] = v["format"] / v["n"]
        metrics[f"eval/{name}_len"] = v["length"] / v["n"]
        for d in range(1, 6):
            if v[f"n_d{d}"] > 0:
                metrics[f"eval/{name}_acc_d{d}"] = v[f"correct_d{d}"] / v[f"n_d{d}"]
    if return_records:
        metrics["_records"] = records
    return metrics


def save_records(records: List[Dict], path: str) -> None:
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
