# Mini DeepSeek-V3 results

Results copied from the saved evaluation report. Ablation runs use equal 0.50B-token budgets. Loss is lower-is-better.

## Pretraining ablations

| Run | Variant | Tokens | Web loss | Math loss | Synthetic loss | Mean |
|---|---|---:|---:|---:|---:|---:|
| `abl-moe` | DeepSeekMoE, aux-loss-free, MTP | 0.50B | 3.3042 | 2.4084 | 0.4781 | 2.0635 |
| `abl-dense` | Dense iso-active FFN | 0.50B | 3.3508 | 2.4458 | 0.4833 | 2.0933 (+0.0297) |
| `abl-auxloss` | MoE with classic auxiliary loss | 0.50B | 3.3112 | 2.4206 | 0.4797 | 2.0705 (+0.0070) |
| `abl-nomtp` | MoE without MTP | 0.50B | 3.3040 | 2.4138 | 0.4800 | 2.0660 (+0.0024) |

## Held-out reasoning evaluation

Greedy decoding; percentages are accuracy and format compliance.

| Run | Arithmetic accuracy | Arithmetic format | Countdown accuracy | Countdown format | GSM8K accuracy | GSM8K format |
|---|---:|---:|---:|---:|---:|---:|
| `sft` | 92.8% | 100.0% | 39.2% | 99.4% | 13.6% | 91.0% |
| `grpo` | 94.7% | 99.9% | 49.7% | 64.9% | 11.7% | 81.8% |
| `grpo-v2` | 94.7% | 100.0% | 49.5% | 99.7% | 12.8% | 91.3% |

## Accuracy by difficulty

| Run | Task | d1 | d2 | d3 | d4 | d5 |
|---|---|---:|---:|---:|---:|---:|
| `sft` | Arithmetic | 100.0% | 100.0% | 100.0% | 84.0% | 80.0% |
| `sft` | Countdown | 53.5% | 49.5% | 37.0% | 39.5% | 16.5% |
| `grpo` | Arithmetic | 100.0% | 100.0% | 99.0% | 88.0% | 86.5% |
| `grpo` | Countdown | 58.5% | 55.0% | 49.0% | 50.0% | 36.0% |
| `grpo-v2` | Arithmetic | 100.0% | 100.0% | 100.0% | 87.5% | 86.0% |
| `grpo-v2` | Countdown | 56.5% | 54.5% | 51.0% | 52.0% | 33.5% |

## Limitations

These are single-run results without multiple seeds or confidence intervals, so small differences may reflect run-to-run variation. GRPO results improve Countdown accuracy over SFT, while GSM8K accuracy does not show a reliable gain. MTP shows no meaningful improvement in this ablation. Treat these measurements as evidence for this run and setup, not as general claims.
