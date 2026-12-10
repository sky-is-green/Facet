# Results

## 2026-12 campaign

The small point was re-measured on Loom v1.0.1 with the Tier A suite, a
context-fit sweep, NIAH, and serving concurrency. Full report:
[`docs/benchmark-2026-12.md`](../docs/benchmark-2026-12.md); raw cells:
[`results/2026-12/`](2026-12/).

Headline: PPL 8.6627, HellaSwag 80.3%, WinoGrande 74.3%, ARC-C 95.05%,
ARC-E 96.97%, GSM8K 93.25% (400), IFEval 79.3% strict, HumanEval 75.61%,
MBPP 50.5% (200), AIME-30 15/30 at 16k / 19/30 with a 32k extension. One card
reaches 256k f16 / 512k q8_0; two cards reach 1M q8_0.

## AIME-30 screen

| file | model | experts | correct |
|---|---|---|---:|
| `aime30-quality-top12.jsonl` | quality IQ2_S/IQ3_XXS | top-12 | 19/30 |
| `aime30-quality-top8.jsonl` | quality IQ2_S/IQ3_XXS | top-8 | 19/30 |
| `aime30-small-top12.jsonl` | small IQ2_XS/IQ2_S | top-12 | **20/30** |
| `aime30-small-top8.jsonl` | small IQ2_XS/IQ2_S | top-8 | 14/30 |
| `aime30-small-k8-16.jsonl` | small IQ2_XS/IQ2_S | per-layer 8/16 | 18/30 |

Count the `grade.correct` fields in each JSONL. The screen is 25 AIME 2025
plus 5 HMMT 2024, 16k cap, thinking high, temperature 1.0. It is directional;
the full 300-item/32k confirm set is a post-release follow-up and has not been
run.

## 32k local smoke

| item | model | completion tokens | wall | result |
|---|---|---:|---:|---|
| `reasoning:aime2025:1` | small, top-12 | 10,590 | 192 s | correct (588) |

This proves the 32k server on the 20 GB GPU / 30 GB host. The full 300-item
confirm is still a separate run.

## CUDA smoke

RTX 4090, 24 GB, compute 8.9, CUDA 11.8, `CMAKE_CUDA_ARCHITECTURES=89`:

| check | result |
|---|---|
| configure/build | RC 0 with UI off, prebuilt UI off, NCCL off |
| 16k text | "The capital of France is **Paris**." 122.3 tok/s |
| MTP | 142.9 tok/s, acceptance 0.474, 14.1 GB VRAM |

The MTP number is a short 96-token chat prompt, not the 512-token spec bench.

## Vision150

| subset | correct | n | accuracy |
|---|---:|---:|---:|
| DocVQA | 50 | 50 | 100% |
| ChartQA | 48 | 50 | 96% |
| MMMU | 33 | 50 | 66% |
| **all** | **131** | **150** | **87.3%** |

Frozen 50 DocVQA + 50 ChartQA + 50 MMMU, F16 mmproj, temperature 0, thinking
high, 1024 completion tokens (MMMU raised from the frozen 64 cap). Grading:
ANLS >= 0.5 (DocVQA), 5% numeric or normalized exact (ChartQA), option letter
(MMMU). 15/50 MMMU items hit the 1024 cap and are counted as misses; raise the
cap for longer reasoning. Images are not redistributed; see `eval/README.md`.

## HellaSwag

| log | model | experts | accuracy |
|---|---|---|---:|
| `hellaswag1000.log` | quality IQ2_S/IQ3_XXS | top-8 | 79.7% |
| `hs-quality-top12.log` | quality IQ2_S/IQ3_XXS | top-12 | 81.3% |
| `hs-small-top12.log` | small IQ2_XS/IQ2_S | top-12 | 80.7% |

1000 tasks, `--hellaswag`, `-c 512`.

## MTP

| log | model | head | n | acceptance | wall |
|---|---|---|---:|---:|---:|
| `mtp-small-q8-top8.log` | small | Q8 | 2 | 0.575 | 5.86 s / 512 |
| `mtp-small-q8-top12.log` | small | Q8 | 2 | 0.628 | 5.99 s / 512 |
| `mtp-small-q8-k8-16.log` | small | Q8 | 2 | 0.674 | 5.88 s / 512 |
| `mtp-small-f16-top8.log` | small | F16 | 2 | 0.543 | 6.28 s / 512 |
| `mtp-compiler-n2.log` | quality | F16 | 2 | 0.686 | 5.40 s / 512 (top-8) |
| `mtp-compiler-n2-top12.log` | quality | F16 | 2 | 0.652 | 6.07 s / 512 (top-12) |
| `mtp-compiler-n3.log` | quality | F16 | 3 | 0.580 | 5.47 s / 512 (top-8) |

Fixed 36-token compiler prompt, 512 completion tokens, greedy. The no-spec
small baseline is 63.6 t/s (`mtp-small-nospec.log`); Q8 top-8 is 87.2 t/s
(1.37x).

## PPL

| model | experts | PPL 200x512 | log |
|---|---|---:|---|
| quality | top-8 | 8.9543 | `wikitext-200x512.log` |
| quality | top-12 | **8.4371** | `ppl-quality-top12.log` |
| quality | top-16 | 8.4393 | - |
| quality | per-layer 8/16 | 8.3840 | - |
| small | top-8 | 9.3012 | - |
| small | top-12 | 8.6939 | `ppl-small-top12.log` |
| small | per-layer 8/16 | 8.5844 | - |

`llama-perplexity` on `corpora/wikitext2-train.txt`, `-c 512 -b 512 -ub 512`,
200 chunks.

## Commands

See `docs/evals.md`. The short version:

```bash
# PPL
llama-perplexity -m <body> --ple <table> -f corpora/wikitext2-train.txt \
  -c 512 -b 512 -ub 512 --chunks 200 \
  --override-kv qwen4exp.expert_used_count=int:8   # A3B A/B; release is baked at 12

# AIME
python scripts/qwen4-hard-eval.py --url <server>/v1/chat/completions \
  --family reasoning --max-tokens 16384 --concurrency 3 \
  --temperature 1.0 --effort high --thinking on --limit 30 \
  --out results/aime30-small-top12.jsonl

# MTP
BIN=/path/to/llama-server TABLE=/path/to/ple-table.gguf \
  scripts/spec_bench.sh <body> small-q8 2 512

# Vision150 (server with --mmproj)
python scripts/vision150_eval.py \
  --items eval/vision150/items.jsonl --images /path/to/vision150 \
  --out results/vision150-small-top12.jsonl --max-tokens 1024
```
