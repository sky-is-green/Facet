# Results

## 2026-12-29 current quality = D3 (Strata strong gate)

D3 replaces the previous quality point:
`Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_S-IQ3_XXS.gguf` (14,996,171,104 B;
package 26,455,691,616 B; sha256
`79086648cd68a961d9bb86942edaa26195415c467481ad14a7abfecc3624430f`). It was
evaluated through Strata `q4_facet` on GPU1 (stock single-pass, top-12, MTP
spec 8, fast RDNA23); the small column is the frozen Loom cap-extended
reference.

| gate | small (Loom ref) | quality = D3 (Strata) |
|---|---:|---:|
| WikiText-2 test / C4 / GSM8K-train / code-eval PPL | 7.6044 / 13.0761 / 1.7187 / 1.6309 | **7.3003 / 12.4539 / 1.5865 / 1.6072** |
| HellaSwag / WinoGrande 1000 | 80.3% / 74.3% | **82.2%** / 73.8% |
| AIME-30 32K xhigh | 20/30 (cap-ext) | **23/30** (0 caps) |
| MATH-500-100 32K xhigh | 96/100 | **98/100** (86 raw + 12 salvage) |
| GPQA-Diamond 198 32K xhigh | 160/198 | **176/198** (0 caps) |
| reasoning100 64K xhigh | 88/100 | 86/100 (81 raw + 5 salvage) |
| IFEval-541 strict / loose | 82.26% / 85.03% | **82.81% / 86.32%** (448/467) |
| Vision150 F16 | **143/150** (cap-ext, Loom) | 137/150 (Strata, 0 caps; 50/47/40) |
| tools100 strict / state-correct diag | 62 / 75 | 53 / 73 |
| coding25 frozen / language-aware diag | 4 / 9 | 7 / 8 |

Teacher KL on the eval-disjoint 32-window slice: D3 0.070220 / top-1 90.81%
(previous quality 0.106834; small 0.146756). Full protocol, audit, paired
statistics and caveats: [`docs/strong-gate.md`](../docs/strong-gate.md); raw
evidence: [`results/strong-gate-d3/`](strong-gate-d3/) and
[`results/calibration-allocation/`](calibration-allocation/). D3 was built
from the F16/FP8 teacher pass with a 712-entry teacher imatrix over 131,072
eval-disjoint mixed calibration tokens; recipe and sizes are in
[`docs/method.md`](../docs/method.md) and
[`docs/selection.md`](../docs/selection.md) §11.

## 2026-12-30..31 small-refresh candidates (not promoted)

Two small candidates were tested through the same Strata strong gate as D3.
Neither replaced the released small checkpoint; full report:
[`docs/research/2026-12-session-report.md`](../docs/research/2026-12-session-report.md);
raw evidence: [`results/small-refresh-2026-12/`](small-refresh-2026-12/).

| gate | small-tail20 | small-D1 | current small (Loom ref) | D3 quality |
|---|---:|---:|---:|---:|
| WikiText-2 test / C4 / GSM8K-train / code-eval PPL | 7.5582 / 12.9291 / 1.6314 / 1.6236 | 7.5683 / 12.9056 / 1.6338 / 1.6265 | 7.6044 / 13.0761 / 1.7187 / 1.6309 | 7.3003 / 12.4539 / 1.5865 / 1.6072 |
| HellaSwag / WinoGrande 1000 | 81.6% / 74.0% | 81.1% / 73.0% | 80.3% / 74.3% | 82.2% / 73.8% |
| AIME-30 32K xhigh | 18/30 raw (0 caps) | 22/30 raw (0 caps) | 20/30 cap-ext | 23/30 |
| MATH-500-100 32K xhigh | 99/100 (91+8 salvage) | 98/100 (91+7 salvage) | 96/100 cap-ext | 98/100 |
| GPQA-Diamond 198 32K xhigh | 169/198 (85.35%) | 166/198 (83.84%) | 160/198 cap-ext | 176/198 |
| reasoning100 64K xhigh | 84/100 (79+5) | 87/100 (81+6) | 88/100 cap-ext | 86/100 |
| IFEval-541 strict / loose | 433/457 = 80.04% / 84.47% | 444/462 = 82.07% / 85.40% | 445/460 = 82.26% / 85.03% | 448/467 = 82.81% / 86.32% |
| Vision150 F16 | 139/150 | 135/150 | 143/150 cap-ext | 137/150 |
| tools100 strict / state-correct | 58 / 75 | 57 / 72 | 62 / 75 | 53 / 73 |
| coding25 frozen / language-aware | 5 / 7 | 5 / 6 | 4 / 9 cap-ext | 7 / 8 |

Neither candidate shows a significant win over current small; D1 has a
significant Vision150 regression (135 vs 143 cap-extended, 0/8 flips,
p=.0078). tail20 is broadly tied (all paired p>=.09), mixed on capability and
8,196,096 B smaller; D1 is 5,115,904 B smaller. Teacher KL on the 32-window
slice: tail20 0.121306, D1 0.121476 (small 0.146756; D3 0.070220). Next
low-risk small path: validate the Q8 projector on full Vision150 for the
existing zero-core-change `small-MTP-Q4K + Q8` package (23.601 GB).

## 2026-12-24..26 previous-quality stronger gate, audits and follow-ups (archived)

Corrected cap-extended scores for the two previous release points (small /
previous quality): AIME-30 20/30 vs **23/30**; MATH-500-100 96/100 vs
**100/100**; GPQA-Diamond 160/198 vs **161/198**; reasoning100 88/100 both;
IFEval strict/loose 82.26%/85.03% vs **82.44%/85.95%**; Vision150 F16
**143/150** vs 142/150; coding25 diagnostic 9/25 vs **10/25**; tools100
state-correct diagnostic 75 vs **76** (stored strict 62 vs 59). PPL
(WikiText-2 test / C4 / GSM8K-train / code-eval): small 7.6044 / 13.0761 /
1.7187 / 1.6309; previous quality **7.4728 / 12.7687 / 1.6153 / 1.6229**.
Exact paired differences are mostly non-significant. Full protocol:
[`docs/strong-gate-previous-quality.md`](../docs/strong-gate-previous-quality.md);
failure audit:
[`results/strong-gate/quality-audit/QUALITY-FAILURE-AUDIT.md`](strong-gate/quality-audit/QUALITY-FAILURE-AUDIT.md).
Historical follow-ups: [`docs/quality-plus.md`](../docs/quality-plus.md),
[`docs/overthinking.md`](../docs/overthinking.md),
[`docs/calibration-allocation.md`](../docs/calibration-allocation.md).

> **Scope of the raw tables below.** Unless a row is marked D3, sections from
> here down are the 2026-12 release-era raw records for `small` and the
> **previous** quality body (`quality-IQ2_S-IQ3_XXS.gguf`). Current D3 evidence
> is in [`results/strong-gate-d3/`](strong-gate-d3/) and
> [`docs/strong-gate.md`](../docs/strong-gate.md).

## 2026-12 campaign

The small point was re-measured on Loom v1.0.1 with the Tier A suite, a
context-fit sweep, NIAH, and serving concurrency. Full report:
[`docs/benchmark-2026-12.md`](../docs/benchmark-2026-12.md); raw cells:
[`results/2026-12/`](2026-12/).

Headline: PPL 8.6627, HellaSwag 80.3%, WinoGrande 74.3%, ARC-C 95.05%,
ARC-E 96.97%, GSM8K 93.25% (400), IFEval 79.3% strict, HumanEval 75.61%,
MBPP 50.5% (200), AIME-30 15/30 at 16k / 19/30 with a 32k extension. One card
reaches 256k f16 / 512k q8_0; two cards reach 1M q8_0.

## AIME-30 16K-high screen (2026-12, historical)

| file | model | experts | correct |
|---|---|---|---:|
| `aime30-quality-top12.jsonl` | previous quality IQ2_S/IQ3_XXS | top-12 | 19/30 |
| `aime30-quality-top8.jsonl` | previous quality IQ2_S/IQ3_XXS | top-8 | 19/30 |
| `aime30-small-top12.jsonl` | small IQ2_XS/IQ2_S | top-12 | **20/30** |
| `aime30-small-top8.jsonl` | small IQ2_XS/IQ2_S | top-8 | 14/30 |
| `aime30-small-k8-16.jsonl` | small IQ2_XS/IQ2_S | per-layer 8/16 | 18/30 |

These are the 2026-12 directional screen files: 25 AIME 2025 plus 5 HMMT
2024, 16K cap, thinking high, temperature 1.0. Current D3 strong-gate AIME-30
uses 32K `xhigh` and is in the top table / `strong-gate-d3/raw/` (D3 23/30,
small reference 20/30 cap-extended).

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
Current D3 quality ran Vision150 on Strata: 137/150 (DocVQA 50/50, ChartQA
47/50, MMMU 40/50), zero caps; see `strong-gate-d3/raw/vision150-f16.jsonl`.
The table above is the historical small raw run (131/150 before cap-extended
reruns); the current small reference is 143/150 cap-extended.

## HellaSwag (2026-12 Loom, historical)

| log | model | experts | accuracy |
|---|---|---|---:|
| `hellaswag1000.log` | previous quality IQ2_S/IQ3_XXS | top-8 | 79.7% |
| `hs-quality-top12.log` | previous quality IQ2_S/IQ3_XXS | top-12 | 81.3% |
| `hs-small-top12.log` | small IQ2_XS/IQ2_S | top-12 | 80.7% |

1000 tasks, `--hellaswag`, `-c 512`. Current D3 quality measured **82.2%**
HS and **73.8%** WG on the same 1000 tasks through Strata
(`strong-gate-d3/choice/`); the small strong-gate reference is 80.3% / 74.3%.

## MTP

| log | model | head | n | acceptance | wall |
|---|---|---|---:|---:|---:|
| `mtp-small-q8-top8.log` | small | Q8 | 2 | 0.575 | 5.86 s / 512 |
| `mtp-small-q8-top12.log` | small | Q8 | 2 | 0.628 | 5.99 s / 512 |
| `mtp-small-q8-k8-16.log` | small | Q8 | 2 | 0.674 | 5.88 s / 512 |
| `mtp-small-f16-top8.log` | small | F16 | 2 | 0.543 | 6.28 s / 512 |
| `mtp-compiler-n2.log` | previous quality | F16 | 2 | 0.686 | 5.40 s / 512 (top-8) |
| `mtp-compiler-n2-top12.log` | previous quality | F16 | 2 | 0.652 | 6.07 s / 512 (top-12) |
| `mtp-compiler-n3.log` | previous quality | F16 | 3 | 0.580 | 5.47 s / 512 (top-8) |

Fixed 36-token compiler prompt, 512 completion tokens, greedy. The no-spec
small baseline is 63.6 t/s (`mtp-small-nospec.log`); Q8 top-8 is 87.2 t/s
(1.37x). D3 quality uses the pure Q4_K head in-body and ran MTP `--spec 8`
throughout the Strata strong gate; acceptance on this fixed prompt was not
separately logged.

## PPL 200x512 train (2026-12 Loom, historical)

| model | experts | PPL 200x512 | log |
|---|---|---:|---|
| previous quality | top-8 | 8.9543 | `wikitext-200x512.log` |
| previous quality | top-12 | **8.4371** | `ppl-quality-top12.log` |
| previous quality | top-16 | 8.4393 | - |
| previous quality | per-layer 8/16 | 8.3840 | - |
| small | top-8 | 9.3012 | - |
| small | top-12 | 8.6939 | `ppl-small-top12.log` |
| small | per-layer 8/16 | 8.5844 | - |

`llama-perplexity` on `corpora/wikitext2-train.txt`, `-c 512 -b 512 -ub 512`,
200 chunks (train split). Current D3 quality WikiText-2 **test** PPL is
**7.3003** at 200x512 on Strata (small reference 7.6044; full four-domain
strong gate in the top table and `strong-gate-d3/ppl/`).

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

## 2026-12-21..23 selection and shrink campaign

Full tables, paired statistics and decisions: [`docs/selection.md`](../docs/selection.md),
[`docs/runtime.md`](../docs/runtime.md), and [`docs/evals.md`](../docs/evals.md).

### PLE precision A/B (small body; only `--ple` swapped)

| table | total package | PPL 20x512 | HS1000 | WG1000 | AIME-30 (3 runs) |
|---|---:|---:|---:|---:|---:|
| Q4_G128 | 23.41 GB | 9.1542 | 80.3% | 74.3% | 18, 15, 14 -> 15.67 mean |
| Q8_0 | 34.61 GB | 9.1311 | 80.6% | 73.8% | - |
| BF16 | 53.81 GB | 9.1322 | 80.0% | 73.6% | 20, 16, 16 -> 17.33 mean |

100-item reasoning confirm: Q4 52/100 vs BF16 57/100 (p=.30; caps 22 vs 20).
Paired HS/WG deltas are all ns. Q4_G128 stays.

### Matched-size competitors (20x512 PPL; HS/WG 1000; AIME-30 screen)

| arm | package | experts | PPL | HS | WG | AIME-30 |
|---|---:|---:|---:|---:|---:|---:|
| Facet small + Q4 | 23.41 GB | top-12 | 9.1542 | 80.3% | 74.3% | 15.67 mean |
| Unsloth UD-IQ2_XXS | 23.40 GB | top-8 | 8.2308 | 80.7% | 72.5% | 15/30 |
| ISTA IQ2_S + Q4 | 23.95 GB | top-8 | 8.9244 | 81.1% | 71.0% | 16/30 |
| Facet previous quality + Q4 | 25.56 GB | top-12 | 8.7707 | 81.7% | 73.9% | 17/30 |
| Unsloth UD-IQ2_S | 25.54 GB | top-8 | 8.1218 | 81.1% | 73.2% | 17/30 |
| ISTA IQ3_XXS + Q4 | 26.10 GB | top-8 | 8.6494 | 83.3% | 72.7% | 18/30 |

PPL order does not predict HS/WG/AIME; see `docs/selection.md` §4.

### Shrink candidates (not yet on HF)

| candidate | body | + Q8 mmproj | + table | evidence |
|---|---:|---:|---:|---|
| small-MTP-Q4K | 12.427 GB | 13.041 GB | 23.601 GB | core unchanged; -0.712 GB; MTP acc 0.567; runtime peak 11.2/11.7 GB |
| previous quality-MTP-Q4K (superseded by D3) | 13.769 GB | 14.383 GB | 24.943 GB | old candidate; core unchanged; fits 12 GB at cache 6656 (11.0/11.5 GB) |

MACaQ-R external comparator, allocation arms and VQ refinement pilot:
`docs/selection.md` §7. None promoted.

### 12 GB ship profile

`MOE_EXPERT_CACHE_MIB=6144`, 16K f16 KV, MTP n=2, F16 mmproj -> peak
11.1 GB VRAM / 11.6 GB MEM_USAGE, host VmHWM ~14.5-14.9 GiB; 32K q8_0
profile 11.2/11.6 GB. Cache sweep and context/vision/warm-start details:
`docs/runtime.md`.
