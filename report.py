"""
report.py — turn evaluate.py outputs (<ckpt_dir>/<run>/eval_<run>.json) into the Markdown results tables.

    python report.py --ckpt_dir /kaggle/working/checkpoints                 # prints + writes results.md
    python report.py --ckpt_dir ckpts --ablation_runs abl-moe,abl-dense,abl-auxloss,abl-nomtp --rl_runs sft,grpo
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

ABL_LABELS = {
    "abl-moe": "DeepSeekMoE, aux-loss-free, MTP (baseline)",
    "abl-dense": "Dense iso-active FFN",
    "abl-auxloss": "MoE with classic aux loss",
    "abl-nomtp": "MoE without MTP",
}


def load_evals(ckpt_dir: str) -> Dict[str, Dict]:
    out = {}
    for p in glob.glob(os.path.join(ckpt_dir, "*", "eval_*.json")):
        with open(p) as f:
            d = json.load(f)
        out[d.get("run_name") or os.path.basename(os.path.dirname(p))] = d
    return out


def _f(v: Optional[float], pct: bool = False) -> str:
    if v is None:
        return "–"
    return f"{100 * v:.1f}%" if pct else f"{v:.4f}"


def ablation_table(ev: Dict[str, Dict], runs: List[str]) -> str:
    rows = ["| Run | Variant | tokens | val loss web | val loss math | val loss synthetic | mean |",
            "|---|---|---|---|---|---|---|"]
    def mean_loss(d):
        got = [d.get(f"val/{s}_loss") for s in ("fineweb_edu", "finemath", "synthetic")]
        got = [v for v in got if v is not None]
        return sum(got) / len(got) if got else None

    base = mean_loss(ev.get(runs[0], {})) if runs else None
    for r in runs:
        d = ev.get(r)
        if not d:
            rows.append(f"| {r} | {ABL_LABELS.get(r, '')} | – | – | – | – | not evaluated |")
            continue
        vals = [d.get(f"val/{s}_loss") for s in ("fineweb_edu", "finemath", "synthetic")]
        got = [v for v in vals if v is not None]
        mean = sum(got) / len(got) if got else None
        delta = f" ({mean - base:+.4f})" if (mean is not None and base is not None and r != runs[0]) else ""
        tok = d.get("tokens_seen")
        tok_s = f"{tok / 1e9:.2f}B" if tok else "–"
        rows.append(f"| {r} | {ABL_LABELS.get(r, '')} | {tok_s} | " + " | ".join(_f(v) for v in vals)
                    + f" | {_f(mean)}{delta} |")
    return "\n".join(rows)


def rl_table(ev: Dict[str, Dict], runs: List[str]) -> str:
    sets = ("arith", "countdown", "gsm8k")
    rows = ["| Run | " + " | ".join(f"{s} acc | {s} format" for s in sets) + " |",
            "|---|" + "---|" * (2 * len(sets))]
    for r in runs:
        d = ev.get(r)
        if not d:
            rows.append(f"| {r} | " + " | ".join("–" for _ in range(2 * len(sets))) + " |")
            continue
        rows.append(f"| {r} | " + " | ".join(f"{_f(d.get(f'eval/{s}_acc'), True)} | {_f(d.get(f'eval/{s}_format'), True)}"
                                            for s in sets) + " |")
    rows += ["", "Accuracy by difficulty level (1 = easiest):", "",
             "| Run | Task | d1 | d2 | d3 | d4 | d5 |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        d = ev.get(r, {})
        for s in ("arith", "countdown"):
            if any(f"eval/{s}_acc_d{k}" in d for k in range(1, 6)):
                rows.append(f"| {r} | {s} | " + " | ".join(_f(d.get(f"eval/{s}_acc_d{k}"), True) for k in range(1, 6)) + " |")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--ablation_runs", default="abl-moe,abl-dense,abl-auxloss,abl-nomtp")
    ap.add_argument("--rl_runs", default="sft,grpo")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ev = load_evals(a.ckpt_dir)
    md = ["# Results", "", f"Evaluations found: {', '.join(sorted(ev)) or 'none'}", "",
          "## Pretraining ablations (equal token budget, per-source validation loss, lower is better)", "",
          ablation_table(ev, [r for r in a.ablation_runs.split(",") if r]), "",
          "## Reasoning: SFT vs SFT + Dr. GRPO/DAPO (greedy, held-out sets)", "",
          rl_table(ev, [r for r in a.rl_runs.split(",") if r]), ""]
    text = "\n".join(md)
    print(text)
    out = a.out or os.path.join(a.ckpt_dir, "results.md")
    with open(out, "w") as f:
        f.write(text)
    print(f"\n-> {out}")
    return text


if __name__ == "__main__":
    main()
