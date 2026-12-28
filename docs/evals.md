# Evaluations

The protocol is frozen: do not edit an item, grader, or image after a run; a
change is a new protocol version. Raw result tables are in
[`../results/summary.md`](../results/summary.md), and the decision record is
[`selection.md`](selection.md). What these tests do and do not resolve, plus
the missing-measurement register, is in [`metrics.md`](metrics.md); the
codebook comparison is in [`codebooks.md`](codebooks.md).

## 1. Perplexity

`llama-perplexity` on `corpora/wikitext2-train.txt` (wikitext-2 train),
`-c 512 -b 512 -ub 512`, `-ngl 99 -fa on`, `--ple <table>`:

```bash
llama-perplexity -m <body> --ple <table> \
  -f corpora/wikitext2-train.txt -c 512 -b 512 -ub 512 \
  --chunks 20 -ngl 99 -fa on
```

- **20x512** is the fast distribution gate used during sweeps; **200x512** is
  the confirm. The release/campaign headline PPL is 200x512.
- `llama-perplexity` prints cumulative `[n]PPL` values. For paired chunk-level
  statistics we reconstruct per-chunk NLL from consecutive cumulative values:
  `d_i = i*ln(PPL_i) - (i-1)*ln(PPL_{i-1})`, then compare `d_i` arm minus
  reference (paired, 200 chunks). Report the mean dNLL, standard error, t, and
  `exp(mean)-1` percentage.
- A run-to-run drift of a few percent exists between engine builds; compare
  controls run in the same binary. Controls: sweep base-small 8.728 vs
  release-era 8.694; base-quality 8.407 vs published 8.437.

## 2. HellaSwag / WinoGrande

`llama-perplexity` 0-shot raw loglikelihood on the frozen corpora:

```bash
llama-perplexity -m <body> --ple <table> \
  -f corpora/hellaswag_val_full.txt --hellaswag --hellaswag-tasks 1000 \
  -c 512 -b 512 -ub 512 -ngl 99 -fa on

llama-perplexity -m <body> --ple <table> \
  -f corpora/winogrande-debiased-eval.csv --winogrande --winogrande-tasks 1000 \
  -c 512 -b 512 -ub 512 -ngl 99 -fa on
```

On `qwen4exp`, apply the eval-only no-share patch from
[`scripts/bench-2026-12/perplexity-ple-noshare.patch`](../scripts/bench-2026-12/perplexity-ple-noshare.patch);
the stock shared-prefix batch trips the PLE multi-sequence guard. The
hardcoded task-selection seed in `perplexity.cpp` is the same for every arm,
so all comparisons are paired. Parse cumulative accuracy logs into per-task
correct/incorrect bits and run exact two-sided McNemar on discordant tasks.

The PPL and HellaSwag corpora are the standard wikitext-2 train file and the
HellaSwag validation set; they are not redistributed here. WinoGrande uses the
frozen validation CSV. Image sources for Vision150 are in `eval/README.md`.

## 3. Reasoning: AIME-30 screen and 100-item confirm

The frozen set is `eval/qwen4-hard-v1/reasoning.jsonl` (100 items: 25 each
AIME 2025, HMMT 2024, HMMT 2025, MATH-500 level 5). The first 30 items (25
AIME 2025 + 5 HMMT 2024) are the **AIME-30 screen**.

Server for AIME-30 (3 concurrent slots, 16K per slot, one GPU):

```bash
HIP_VISIBLE_DEVICES=1 llama-server -m <body> --ple <table> \
  --lazy-mode auto -c 49152 -np 3 -ngl 99 -fa on -fit off --jinja \
  --host 127.0.0.1 --port 1291
python scripts/qwen4-hard-eval.py \
  --url http://127.0.0.1:1291/v1/chat/completions \
  --family reasoning --limit 30 --max-tokens 16384 --concurrency 3 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --effort high --thinking on \
  --out results/aime30.jsonl
```

Server for the **100-item reasoning confirm**: same, with `-c 98304 -np 3`
(32K per slot) and `--limit 100 --max-tokens 32768`. This is the reasoning
third of the planned 300-item/32k confirm; coding and tools thirds remain
open. `--family coding` and `--family tools` have their own runners in the
same script.

Grading: `eval/graders/grade_math.py` (answer extraction + equality).
Temperature is 1.0 and no seed is fixed; repeat runs move by about one item, so
report individual runs and totals. The 30-item screen is directional only; a
single item is noise. Caps are counted as incorrect by the grader; in the
stored AIME-30 runs 8-14 of 30 items hit the 16K cap, and the 100-item confirm
had 20-22 caps at 32K. Report cap counts with every score; a higher/no-cap
protocol at `xhigh` is a P0 gap in [`metrics.md`](metrics.md).

## 4. Vision150

Frozen `eval/vision150/items.jsonl` (50 DocVQA + 50 ChartQA + 50 MMMU). One
image per request against a `llama-server --mmproj`; protocol is temperature
0, thinking high, 1024 completion tokens. The frozen manifest caps MMMU at 64;
our runs raise MMMU to 1024 because the model reasons before the option letter
and record the deviation.

```bash
llama-server -m <body> --ple <table> --mmproj <mmproj> \
  --image-min-tokens 1024 -c 16384 -np 1 -ngl 99 -fa on -fit off -cmoe --jinja \
  -ctk f16 -ctv f16 --spec-type draft-mtp --spec-draft-n-max 2 \
  --host 127.0.0.1 --port 1293

python scripts/vision150_eval.py \
  --url http://127.0.0.1:1293/v1/chat/completions \
  --items eval/vision150/items.jsonl \
  --images /path/to/vision150 \
  --out results/vision150.jsonl --max-tokens 1024
```

The release run (small, top-12, F16 mmproj) is **131/150** (DocVQA 50/50,
ChartQA 48/50, MMMU 33/50); 15/50 MMMU items hit the 1024 cap and count as
misses. Paired F16-vs-Q8 mmproj dev check on a frozen 30-item slice (10 each):
28/30 vs 28/30 with two opposing flips; end VRAM 10.8/11.3 vs 11.1/11.5 GB,
so Q8_0 saves 0.285 GB with no detected vision loss on the paired slice.

## 5. MTP acceptance

Fixed 36-token compiler prompt, 512 completion tokens, greedy, server with
`--spec-type draft-mtp --spec-draft-n-max N`, `-c 4096 -np 1`. Acceptance is
`draft_n_accepted / draft_n` from the server timing block. Script:
[`scripts/spec_bench.sh`](../scripts/spec_bench.sh) (set `BIN` and `TABLE`).

```bash
BIN=<llama-server> TABLE=<table> scripts/spec_bench.sh <body> <tag> 2 512
```

Results are in [`selection.md`](selection.md) §6 (MTP head sweep) and the
campaign report: small release Q8 0.5625, quality F16 0.6256, Q4_K 0.567 /
0.609. MTP adds ~1.3 GB peak MEM_USAGE in the 12 GB profile and ~+32% warm
decode; keep n=2.

## 6. Runtime, memory and cache protocol

The Strata 12 GB profile uses `--expert-cache 5376` (with `--mmap-experts
--ple-io direct`, keeping the PLE table on host/SSD). The Loom backup 12 GB
profile uses `MOE_EXPERT_CACHE_MIB` (env) to cap the Loom expert arena with
`-cmoe -fit off -fa on` and `--ple`. Protocol
for the cache sweep: eight frozen prompts (`eval/runtime-prompts-v1.jsonl`),
temp 0, 192 decode tokens each, sequential, cold start
(`MOE_EXPERT_HEATMAP=0`). Full-package validation adds one 13.2K-token prompt
and 6 vision items. VRAM/MEM_USAGE are sampled for 2 s with `amd-smi`; host
RAM is server VmHWM. Exact tables and server commands are in
[`runtime.md`](runtime.md).

## 7. Results summary

### Released points (2026-12-10 release and campaign rerun)

| point | experts | PPL 200x512 (release / campaign) | HS1000 | WG1000 | AIME-30 | MTP n=2 |
|---|---|---:|---:|---:|---:|---:|
| small | top-8 | 9.3012 / - | - | - | 14/30 | 0.575 |
| **small** | **top-12** | **8.6939 / 8.6627** | **80.7% / 80.3%** | **74.3%** (campaign) | **20/30 release; 15/30 strict campaign, 19/30 with 32K extension** | **0.628** |
| small | per-layer 8/16 | 8.5844 / - | - | - | 18/30 | 0.674 |
| quality | top-8 | 8.9543 / - | 79.7% | - | 19/30 | 0.686 |
| **quality** | **top-12** | **8.4371** | **81.3%** | **73.9%** (2026-12 gate) | 19/30 | **0.652** |
| quality | top-16 | 8.4393 / - | - | - | - | - |
| quality | per-layer 8/16 | 8.3840 / - | - | - | - | - |

Vision150 small top-12 F16: **131/150** (DocVQA 50/50, ChartQA 48/50, MMMU
33/50; 15 MMMU capped). HellaSwag/WinoGrande campaign: 80.3% / 74.3% (1000
each). The release-screen AIME 20/30 and campaign 15/30 are different
temperature-1.0 draws; the campaign extension solves 4 of 12 capped items at
32K, giving 19/30.

### PLE precision A/B (same small body, table swapped)

| table | total package | PPL 20x512 | HS1000 | WG1000 | AIME-30 (3 runs) |
|---|---:|---:|---:|---:|---:|
| **Q4_G128** | 23.41 GB | 9.1542 | **80.3%** | **74.3%** | 18, 15, 14 -> 15.67 mean |
| Q8_0 | 34.61 GB | 9.1311 | 80.6% | 73.8% | - |
| BF16 | 53.81 GB | 9.1322 | 80.0% | 73.6% | 20, 16, 16 -> 17.33 mean |

100-item reasoning confirm: Q4 **52/100**, BF16 **57/100** (+5 pts, 5/10
discordant, p=.30); caps 22 vs 20. HS/WG paired deltas vs Q4 all ns (p>=.50).
Keep Q4_G128.

### Matched-size competitors

| arm | package | experts | PPL 20x512 | HS1000 | WG1000 | AIME-30 |
|---|---:|---:|---:|---:|---:|---:|
| Facet small + Q4 | 23.41 GB | top-12 | 9.1542 | 80.3% | **74.3%** | 15.67 mean |
| Unsloth UD-IQ2_XXS | 23.40 GB | top-8 | **8.2308** | 80.7% | 72.5% | 15/30 |
| ISTA GSQ-RCO IQ2_S + Q4 | 23.95 GB | top-8 | 8.9244 | 81.1% | 71.0% | 16/30 |
| Facet quality + Q4 | 25.56 GB | top-12 | 8.7707 | 81.7% | 73.9% | 17/30 |
| Unsloth UD-IQ2_S | 25.54 GB | top-8 | **8.1218** | 81.1% | 73.2% | 17/30 |
| ISTA GSQ-RCO IQ3_XXS + Q4 | 26.10 GB | top-8 | 8.6494 | **83.3%** | 72.7% | **18/30** |

See [`selection.md`](selection.md) §4 for paired deltas and
[`benchmark-2026-12.md`](benchmark-2026-12.md) for the full Tier A campaign.

### Allocation / shrink / MACaQ (2026-12-21..23)

All decision tables and paired statistics are in
[`selection.md`](selection.md) §§5-7: matched-byte allocation sweep, shrink
levers, candidate package sizes, MACaQ external comparator and allocation
arms, and the failed VQ refinement pilot. Short version: Q6_K body and Q5_K
embedding/head stay; MTP Q4_K and Q8_0 mmproj are candidate wins;
small-MTP-Q4K (23.601 GB) is the zero-core-change shrink; quality-MTP-Q4K
(24.943 GB) fits 12 GB at cache 6656.

### Stronger gate, failure audit and cap corrections (2026-12-24..26)

Full protocol, harness fixes and per-task cap accounting:
[`strong-gate.md`](strong-gate.md); raw evidence:
[`results/strong-gate/`](../results/strong-gate/).

| gate | small | quality |
|---|---:|---:|
| AIME-30 32K xhigh, cap-extended | 20/30 | **23/30** |
| MATH-500-100 32K, cap-extended | 96/100 | **100/100** |
| GPQA-Diamond 198 32K, cap-extended | 160/198 | **161/198** |
| reasoning100 64K, cap-extended | 88/100 | 88/100 |
| IFEval-541 strict / loose, cap-extended | 82.26% / 85.03% | **82.44% / 85.95%** |
| Vision150 F16, cap-extended | **143/150** | 142/150 |
| coding25 language-aware diagnostic | 9/25 | **10/25** |
| tools100 state-correct diagnostic | 75/100 | **76/100** |
| PPL WikiText-2 / C4 / GSM8K-train / code-eval | 7.6044 / 13.0761 / 1.7187 / 1.6309 | **7.4728 / 12.7687 / 1.6153 / 1.6229** |

Exact paired effective differences (quality vs small): AIME +10.0 pt
(p=.375), MATH +4.0 pt (p=.125), GPQA +0.51 pt (p=1.0), reasoning100 0
(p=1.0), coding diagnostic +4 pt (p=1.0), IFEval strict +0.18 pt (p=1.0),
Vision −0.67 pt (p=1.0), tools stored −3 pt (p=.51). Quality still leads PPL
and the numerical reasoning mean; most capability gates are tied after caps
and harness fixes. The frozen `math-verify` thread bug, extractor misses,
coding runner and tools state caveats are documented in
[`strong-gate.md`](strong-gate.md) and
[`QUALITY-FAILURE-AUDIT.md`](../results/strong-gate/quality-audit/QUALITY-FAILURE-AUDIT.md).
Related follow-ups: [`quality-plus.md`](quality-plus.md) (partial precision
ablation, weights scrubbed), [`overthinking.md`](overthinking.md) (not
default), [`calibration-allocation.md`](calibration-allocation.md)
(calibration/proxy/allocator experiments).

## 8. Raw evidence

- Frozen corpora and sets: `eval/` (graders in `eval/graders/`).
- Stronger gate / audit raw evidence: `results/strong-gate/`; calibration,
  proxy and allocation evidence: `results/calibration-allocation/`.
- Published release results: `results/aime30-*.jsonl`,
  `results/vision150-small-top12.*`, `results/hellaswag1000.log`,
  `results/hs-*.log`, `results/ppl-*.log`, `results/2026-12/`.
- 2026-12-21..23 campaign outputs (working archive): `work/facet-finish/eval/aime30/` (PLE repeats),
  `eval/aime30-competitors/`, `eval/confirm100/`,
  `smaller/ppl/`, `smaller/logs/` (shrink/gate/MACaQ),
  `smaller/runtime-ship/`, `smaller/vision/`, `logs/runtime-matrix/`,
  `smaller/bench/` (candidate confirm).
- Metric power/noise analysis (HS/WG item reconstruction and MDE):
  computed from those logs; method in [`metrics.md`](metrics.md) §2.
