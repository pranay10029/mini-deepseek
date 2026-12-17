# Mini DeepSeek-V3 from scratch (≈92M params, 42M active) — pretraining → SFT → GRPO on 2× T4

A from-scratch PyTorch reimplementation of the DeepSeek-V3 recipe at small scale, trained on Kaggle's free
T4 × 2 (and Colab), with every component written and unit-tested by hand (no `transformers`, `peft`, `trl`,
or custom kernels).

| Component | What is implemented |
|---|---|
| **MLA** | Multi-head latent attention with decoupled RoPE, latent RMSNorms, compressed KV cache (8× smaller than MHA), inference-time weight absorption (3.4× faster attention decode) |
| **DeepSeekMoE** | 2 shared + 16 routed fine-grained experts (top-4), sigmoid routing, **auxiliary-loss-free** bias balancing with DDP-synchronised counts, V3's sequence-wise balance loss |
| **MTP** | Depth-1 multi-token prediction sharing embeddings/head, `strip_mtp()` after pretraining |
| **Training** | DDP (`torchrun`), FP16 + GradScaler on T4 / BF16 on Ampere (auto-detected), WSD schedule, AdamW or Muon, bit-identical resume, HF-Hub checkpoint sync |
| **Post-training** | SFT on `<think>…</think>\boxed{}` data, then **GRPO with Dr. GRPO + DAPO** (clip-higher, dynamic sampling, token-level loss, overlong filtering, k3 KL) on verifiable Countdown / arithmetic, adaptive curriculum |

## Repository map

```
config.py               ModelConfig / Pretrain-, SFT-, GRPOConfig (every field is a CLI flag), param counter, precision policy
model/                  common.py (RMSNorm, RoPE, SwiGLU) · mla.py · moe.py · mtp.py · block.py · loss.py · deepseek.py
data_prep.py            tokenizer + 2.5B-token uint16 shards + SFT data + eval sets (streams from the HF Hub)
data/                   tasks.py (chat format, rewards, generators, parsers) · loader.py (deterministic resumable loaders)
rl/                     rollout.py (generation, scoring, evaluation) · grpo.py (advantages, loss, curriculum)
train_pretrain.py       train_sft.py       train_grpo.py       evaluate.py       report.py
notebooks/              00_data_prep … 06_evaluate_and_report · 07_hf_cleanup (Kaggle-ready)
utils/                  distributed · session · checkpoint · hf_sync · optim · schedule · logger · runtime
bench/bench_perf.py     throughput / memory benchmark used to choose the defaults
tests/                  test_mla · test_model · test_ddp · test_perf · test_data · test_train (≈75 tests)
```

## Ready-made Kaggle notebooks (`notebooks/`)

Import each with **Kaggle → New Notebook → File → Import Notebook**, set `REPO` once in its first cell, then:

| Notebook | Hardware | How to run | Time |
|---|---|---|---|
| `00_data_prep.ipynb` | CPU | Save & Run All (Commit) | ~4 h |
| `01_gpu_smoke_test.ipynb` | GPU T4 x2 | interactive, **once** before the long jobs | ~15 min |
| `02_pretrain.ipynb` | GPU T4 x2 | Commit; re-commit until `done: step N/N` | 2–3 × 11.3 h |
| `03_sft.ipynb` | GPU T4 x2 | Commit | ~1.5 h |
| `04_grpo.ipynb` | GPU T4 x2 | Commit | ~3–5 h |
| `05_ablations.ipynb` | GPU T4 x2 | Commit once per `VARIANT` | ~4–5 h each |
| `04b_grpo_v2.ipynb` | GPU T4 x2 | Commit | ~5–7 h |
| `06_evaluate_and_report.ipynb` | GPU T4 x2 | Commit (or interactive) | ~30–45 min |
| `07_hf_cleanup.ipynb` | CPU | Run only when needed | ~10 min |

`06` writes `results.md` (the CV tables) via `report.py`, which can also be run on any folder of
`eval_<run>.json` files: `python report.py --ckpt_dir checkpoints`.

## One-time setup

1. **Hugging Face token** (huggingface.co → Settings → Access Tokens → *Write*). Add it as a Kaggle secret
   `HF_TOKEN` (Add-ons → Secrets). Create nothing else: the checkpoint repo is created automatically (private).
2. **Optional W&B**: Kaggle secret `WANDB_API_KEY`. Without it logging goes to `log.jsonl` only.
3. Upload this repository as a Kaggle dataset (e.g. `mini-deepseek-code`).

### Common first cell of every GPU notebook (Accelerator: **GPU T4 x2**, Internet **on**)

Add as inputs: the code dataset and the **output of the data-prep notebook**.

```python
!pip install -q -U huggingface_hub wandb
import glob, os, shutil
src = glob.glob("/kaggle/input/**/mini-deepseek/config.py", recursive=True)[0].rsplit("/", 1)[0]
shutil.rmtree("/kaggle/working/mini-deepseek", ignore_errors=True)
shutil.copytree(src, "/kaggle/working/mini-deepseek")
%cd /kaggle/working/mini-deepseek
from kaggle_secrets import UserSecretsClient
sec = UserSecretsClient()
os.environ["HF_TOKEN"] = sec.get_secret("HF_TOKEN")
try:
    os.environ["WANDB_API_KEY"] = sec.get_secret("WANDB_API_KEY")
except Exception:
    pass
DATA = glob.glob("/kaggle/input/**/data/manifest.json", recursive=True)[0].rsplit("/", 1)[0]
REPO = "LazyPranay01/mini-deepseek-ckpts"          # <- edit once
CK = "/kaggle/working/checkpoints"
print(DATA)
```

Run long jobs with **Save Version → Save & Run All** (background, survives closing the browser). Every script
stops itself after 11.3 h on Kaggle, writes a checkpoint, uploads it to the Hub, and exits cleanly; **re-run the
same notebook** and it continues from the Hub (`--resume_from_hf`). Nothing else to change between sessions.

## Pipeline

### 1. Data (Kaggle CPU notebook, ≈4 h, no GPU quota)
```python
!python data_prep.py --out_dir /kaggle/working/data --tok_train_bytes 3e8
```

### 2. Pretraining (≈24 GPU-hours → 2–3 Kaggle sessions for 2.5B tokens)
```python
!torchrun --standalone --nproc_per_node=2 train_pretrain.py --data_dir {DATA} --ckpt_dir {CK} \
    --run_name pretrain --hf_repo {REPO} --resume_from_hf
```
Defaults: micro-batch 12 × accum 10 × 2 GPUs × 1024 = 245,760 tokens/step, ≈10.2k steps, AdamW lr 1.5e-3,
WSD (500 warmup, last 15% 1-sqrt decay), MTP λ 0.3→0.1 at 68%, expert-bias γ 1e-3 annealed to 0 over the
last 15%, `torch.compile` regions on. Logged: losses, per-layer MaxVio, bias drift, grad-norm, tok/s, ETA,
and per-source validation loss (web / math / synthetic) every 250 steps.

### 3. SFT (≈1.5 h)
```python
!torchrun --standalone --nproc_per_node=2 train_sft.py --data_dir {DATA} --ckpt_dir {CK} \
    --run_name sft --init_from hf:pretrain --hf_repo {REPO} --resume_from_hf
```
Check `eval/*_format` ≳ 0.9 at the end — GRPO needs well-formed completions to get reward signal.

### 4. GRPO (≈3–5 h)
```python
!torchrun --standalone --nproc_per_node=2 train_grpo.py --data_dir {DATA} --ckpt_dir {CK} \
    --run_name grpo --init_from hf:sft --hf_repo {REPO} --resume_from_hf
```
Defaults: 32 prompts × G=8 per step, 2 PPO epochs, ε 0.2/0.28, β=0 (add `--beta_kl 0.01` for the KL
variant), Dr. GRPO advantages, token-level loss, dynamic sampling, curriculum over 5 difficulty levels.
Watch `rollout/reward`, `rollout/acc`, `rollout/kept_groups`, `curriculum/*`, `train/clip_frac`.

### 5. Evaluation
```python
!python evaluate.py --ckpt hf:sft  --hf_repo {REPO} --ckpt_dir {CK} --data_dir {DATA}
!python evaluate.py --ckpt hf:grpo --hf_repo {REPO} --ckpt_dir {CK} --data_dir {DATA}
```
Greedy accuracy / format rate / length per set and per difficulty; writes `eval_<run>.json` plus every
completion in `eval_<run>_records.jsonl` (useful for qualitative examples in a write-up).

## Ablation table (CV)

Rows 1–3 compare **equal-token** short pretraining runs (0.5B tokens each, ≈4–5 h on T4×2 each; Colab can run
them in parallel). Same seed, data order and schedule shape; only the named switch differs.

```bash
# baseline + 3 variants (add --hf_repo/--resume_from_hf as above)
torchrun ... train_pretrain.py --run_name abl-moe     --total_tokens 5e8
torchrun ... train_pretrain.py --run_name abl-dense   --total_tokens 5e8 --model ffn_type=dense
torchrun ... train_pretrain.py --run_name abl-auxloss --total_tokens 5e8 --model balance_mode=aux_loss
torchrun ... train_pretrain.py --run_name abl-nomtp   --total_tokens 5e8 --model use_mtp=False
# score: per-source validation loss
python evaluate.py --ckpt abl-moe --ckpt_dir $CK --data_dir $DATA --val_loss --no_gen      # repeat per run
```

| # | Comparison | Metric | Result |
|---|---|---|---|
| 1 | Dense iso-active (41.95M) vs DeepSeekMoE (42.01M active / 91.6M total) | mean val loss | 2.0933 vs 2.0635 (MoE lower by 0.0297) |
| 2 | Aux-loss (α=0.01) vs aux-loss-free bias routing | mean val loss | 2.0705 vs 2.0635 (aux-loss-free lower by 0.0070) |
| 3 | MTP on vs off | mean val loss | 2.0635 vs 2.0660 (MTP-on lower by 0.0024) |
| 4 | SFT vs SFT + Dr. GRPO/DAPO (`grpo-v2`) | Countdown / arithmetic / GSM8K accuracy | 39.2%→49.5% / 92.8%→94.7% / 13.6%→12.8% |

See [`results/results.md`](results/results.md) for full held-out scores and difficulty breakdowns. Ablations are single-seed; small gaps should be treated cautiously.

## Measured engineering results (Kaggle T4, FP16)

| Item | Result |
|---|---|
| KV cache, MLA vs MHA (same head dims) | 160 vs 1280 values / token / layer (8×) |
| Absorbed vs unabsorbed decode (one MLA layer, B=64, ctx 768) | 1.40 vs 4.10 ms (2.9×) |
| Batched-matmul MoE vs per-expert loop | +11.2% train throughput |
| Dense-expert decoding for generation | +84–97% rollout throughput (5.2k tok/s at B=128) |
| `torch.compile` regions | +8.8%, −0.6 GiB |
| Fused linear+CE (exact, 3e-6) | −3.1% on T4 (bandwidth-bound) → kept off |
| Training throughput | ≈15k tok/s/GPU at micro-batch 12 × 1024 (8–9 GiB) |
| Worst-case routing skew, guarded | 9.17 GiB peak (limit 14.5) |
| Resume | bit-identical weights + optimizer state vs uninterrupted run (CPU, 1 and 2 ranks) |

## Colab (A100 / L4, BF16 auto-selected)

```python
from google.colab import userdata, drive
import os; os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN"); drive.mount("/content/drive")
!python -m utils.hf_sync pull-data --repo LazyPranay01/mini-deepseek-data --out /content/data
# one GPU: double accumulation to keep tokens/step (and therefore the data order) identical to T4 x2
!python train_pretrain.py --data_dir /content/data --grad_accum_steps 20 --hf_repo {REPO} --resume_from_hf
```
Push the data once from the Kaggle data notebook:
`!python -m utils.hf_sync push-data --repo LazyPranay01/mini-deepseek-data --dir /kaggle/working/data`.
Checkpoints move freely between Kaggle and Colab through the Hub; keep `world × accum × micro_bs × seq_len`
constant to continue the exact same run.

## Limitations

Reported ablations use one seed and have no confidence intervals; small differences may be run-to-run noise. GRPO improves Countdown accuracy in this run, but GSM8K accuracy does not show a reliable gain. MTP has no meaningful measured gain at this scale.

## Tests

```bash
python tests/test_mla.py && python tests/test_model.py && python tests/test_perf.py \
  && python tests/test_data.py && python tests/test_train.py
torchrun --standalone --nproc_per_node=2 tests/test_ddp.py      # gradient + expert-bias sync across GPUs
python bench/bench_perf.py                                       # throughput / memory on the current GPU
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torchrun` hangs at start on T4 × 2 | prefix `NCCL_P2P_DISABLE=1 torchrun ...` |
| CUDA OOM | `--micro_batch_size 8 --grad_accum_steps 15` (same tokens/step) |
| `torch.compile` error | `--no-compile` (≈9% slower, identical math) |
| GRPO `kept_groups` ≈ 0 for many steps | all groups have equal rewards: check SFT `eval/*_format`; lower `--temperature` or train SFT longer |
| Want to change GPU count mid-run | keep `world_size × grad_accum_steps` constant (exact resume) |
| Slow checkpoint uploads | raise `--ckpt_every`; uploads run in the background and never block training |
| Strict GPU reproducibility | `--deterministic` (slower; CPU runs are bit-identical by default) |
