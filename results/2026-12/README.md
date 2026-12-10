# 2026-12 benchmark campaign

Frozen rig: Loom v1.0.1 `7da4e564f`, Facet-Qwen4-35B-A4B small
IQ2_XS-IQ2_S, 2 x RX 7900 XT 20 GB, ROCm 7.17.0.

The full write-up is [`docs/benchmark-2026-12.md`](../../docs/benchmark-2026-12.md).

## Files

| file | contents |
|---|---|
| `context-sweep.csv` | single-GPU context-fit cells |
| `context-sweep-dual.csv` | dual-GPU 512k/1M cells |
| `niah.csv` | single-needle and 3-needle NIAH probes |
| `serving.csv` | concurrency 1/2/4 at 16k/32k |
| `aime30-small-top12.jsonl` | AIME-30, 16k cap |
| `aime30-capped-32k.jsonl` | 12 capped AIME items extended to 32k |
| `lm-eval/*.json` | aggregated ARC/GSM8K/IFEval/HumanEval/MBPP results |
| `decode-vs-context.png`, `prefill-vs-context.png` | context scaling |

## Headline

| task | score |
|---|---:|
| PPL 200x512 | 8.6627 |
| HellaSwag 1000 | 80.3% |
| WinoGrande 1000 | 74.3% |
| ARC-C / ARC-E | 95.05% / 96.97% |
| GSM8K 400 | 93.25% |
| IFEval prompt-strict | 79.3% |
| HumanEval | 75.61% pass@1 |
| MBPP 200 | 50.5% pass@1 |
| AIME-30 | 15/30 at 16k; 19/30 with 32k extension |

Context: 256k f16 / 512k q8_0 on one card; 1M q8_0 on two; 1M q4_0 on one
with `-b 128 -ub 32`.
