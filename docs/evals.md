# Evaluations

The protocol is frozen: do not edit an item, grader, or image after a run; a
change is a new protocol version. Raw result tables are in
[`../results/summary.md`](../results/summary.md), and the decision record is
[`selection.md`](selection.md). What these tests do and do not resolve, plus
the missing-measurement register, is in [`metrics.md`](metrics.md); the
codebook comparison is in [`codebooks.md`](codebooks.md).

## 1. Perplexity

The current D3 strong gate measures **four** eval corpora: WikiText-2 test
(200x512), C4-val (50x512), GSM8K-train (50x512) and code-eval (50x512). D3
was run with `scripts/strong-gate-d3/strata_ppl_logpos.py`: one resident
`q4_facet --serve` engine with `--short-read` and `STRATA_LOGPOS`
teacher-forced target log-probs (fp16 KV, exact-parity flags) over 512-token
chunks. Results: **7.3003 / 12.4539 / 1.5865 / 1.6072**; the WikiText-2 test
value reproduces the Loom D3 measurement (7.3003 vs 7.3009). The small column
is the frozen Loom strong-gate reference (7.6044 / 13.0761 / 1.7187 /
1.6309). Current numbers and paired statistics are in
[`strong-gate.md`](strong-gate.md).

The 2026-12 selection sweeps and small/previous-quality PPL used Loom
`llama-perplexity` on `corpora/wikitext2-train.txt` (train split):

```bash
llama-perplexity -m <body> --ple <table> \
  -f corpora/wikitext2-train.txt -c 512 -b 512 -ub 512 \
  --chunks 20 -ngl 99 -fa on
```

- **20x512** was the fast train-PPL gate during sweeps; **200x512** was the
  confirm. The 2026-12 campaign headline used 200x512 train PPL.
- `llama-perplexity` prints cumulative `[n]PPL` values. For paired chunk-level
  statistics we reconstruct per-chunk NLL from consecutive cumulative values:
  `d_i = i*ln(PPL_i) - (i-1)*ln(PPL_{i-1})`, then compare `d_i` arm minus
  reference (paired, 200 chunks). Report the mean dNLL, standard error, t, and
  `exp(mean)-1` percentage.
- A run-to-run drift of a few percent exists between engine builds; compare
  controls run in the same binary. Controls: sweep base-small 8.728 vs
  release-era 8.694; previous base-quality 8.407 vs published 8.437.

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

For the D3 Strata strong gate, `scripts/strong-gate-d3/strata_choice_eval.py`
scores the same 1000 selected tasks through teacher-forced target log-probs:
HS **82.2%**, WG **73.8%**; the small reference is Loom **80.3% / 74.3%**.
The historical train-PPL and HellaSwag corpora are the standard WikiText-2
train file and HellaSwag validation set; they are not redistributed here.
WinoGrande uses the frozen validation CSV. Image sources for Vision150 are in
`eval/README.md`.

## 3. Reasoning, instruction following, tools and coding

The frozen sets under `eval/` are never edited. The current D3 strong gate
([`strong-gate.md`](strong-gate.md)) uses:

- **AIME-30** (25 AIME 2025 + 5 HMMT 2024) at 32K, `xhigh`, temperature 1.0,
  top-p .95, top-k 20;
- **MATH-500-100** (fixed stratified subset), **GPQA-Diamond 198** (public MC
  mirror) and **reasoning100-64K**, all `xhigh`;
- **IFEval-541** (0-shot chat, thinking off, 1024-token cap, temperature 0;
  18 strict-fail capped items rerun at 4096);
- **tools100** (16K, thinking high) and **coding25** (32K, thinking high).

D3 ran on Strata `q4_facet` via `scripts/strong-gate-d3/` (stock single-pass,
top-12, MTP `--spec 8`); `small` is the frozen Loom cap-extended reference
(`strong-gate-previous-quality.md`). Strata reserves answer room in its
thinking budget, so D3 hit **zero** `finish_reason=length` caps on
AIME/MATH/GPQA/reasoning/coding; Loom small used +32K continuations for
capped items and 4096-token reruns for IFEval strict failures. Cap outcomes
are reported separately.

Grading uses `eval/graders/grade_math.py` sequentially on the main thread;
prose-only answers missed by the frozen extractor were audited by hand
(12 MATH and 5 reasoning salvage items for D3) and are listed in
`results/strong-gate-d3/summary-D3-strata.json`. Temperature is 1.0 with no
fixed seed; report individual runs and totals. The 30-item AIME screen is
directional; a single item is noise. The older 16K/high AIME screen and 32K
100-item confirm commands are historical
(`docs/strong-gate-previous-quality.md`, `benchmark-2026-12.md`); do not mix
them with current strong-gate rows. `tools100` and `coding25` remain
diagnostics until their harnesses are fixed.

## 4. Vision150

Frozen `eval/vision150/items.jsonl` (50 DocVQA + 50 ChartQA + 50 MMMU).
Current strong-gate results:

- **D3 quality** (Strata, CPU `strata-vision` reader, F16 mmproj, image tokens
  `min_tokens=1024` / `max_tokens=2116`, 1024-token answers, temperature 0,
  thinking high): **137/150** (DocVQA 50/50, ChartQA 47/50, MMMU 40/50), zero
  length caps from Strata's answer-room policy.
- **Small reference** (Loom, F16 mmproj, temperature 0, thinking high,
  1024-token answers): raw **131/150** (DocVQA 50/50, ChartQA 48/50, MMMU
  33/50; 15/50 MMMU cap hits); 4096-token reruns solved 12/15, giving the
  cap-extended **143/150**. The frozen manifest caps MMMU at 64; our runs
  raise MMMU to 1024 because the model reasons before the option letter and
  record the deviation.

Historical Loom command for the small reference:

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

Paired F16-vs-Q8 mmproj dev check on a frozen 30-item slice (10 each):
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
campaign report: small release Q8 0.5625, previous quality F16 0.6256, Q4_K
0.567 / 0.609. D3 quality uses the pure Q4_K head in-body and ran MTP
`--spec 8` in the Strata strong gate. MTP adds ~1.3 GB peak MEM_USAGE in the
12 GB small profile and ~+32% warm decode; keep n=2 on Loom.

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

### Current released points (2026-12-29, quality = D3)

`small` is unchanged; **quality is D3**
(`Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_S-IQ3_XXS.gguf`), evaluated through
Strata `q4_facet` (stock single-pass, top-12, fast RDNA23, Q4 table, F16
mmproj, MTP spec 8). The small column is the frozen Loom cap-extended strong
gate; details, protocols, audits and paired statistics are in
[`strong-gate.md`](strong-gate.md).

| gate | small (Loom ref) | quality = D3 (Strata) |
|---|---:|---:|
| WikiText-2 test PPL 200x512 | 7.6044 ± 0.090 | **7.3003** |
| C4-val PPL 50x512 | 13.0761 ± 0.340 | **12.4539** |
| GSM8K-train PPL 50x512 | 1.7187 ± 0.026 | **1.5865** |
| code-eval PPL 50x512 | 1.6309 ± 0.020 | **1.6072** |
| HellaSwag1000 / WinoGrande1000 | 80.3% / 74.3% | **82.2%** / 73.8% |
| AIME-30 32K xhigh | 20/30 (cap-extended) | **23/30** (0 caps) |
| MATH-500-100 32K xhigh | 96/100 | **98/100** (86 raw + 12 salvage) |
| GPQA-Diamond 198 32K xhigh | 160/198 | **176/198** (0 caps) |
| reasoning100 64K xhigh | 88/100 | 86/100 (81 raw + 5 salvage) |
| IFEval-541 strict / loose | 82.26% / 85.03% (445/460) | **82.81% / 86.32%** (448/467) |
| Vision150 F16 | **143/150** (cap-extended, Loom) | 137/150 (Strata, 0 caps; 50/47/40) |
| tools100 strict / state-correct diag | 62 / 75 | 53 / 73 |
| coding25 frozen / language-aware diag | 4 / 9 | 7 / 8 |

D3 package: 14,996,171,104 B body (14.996 GB), 26,455,691,616 B with the
10.56 GB table and 0.90 GB F16 mmproj (26.46 GB; 4,734,976 B smaller than
previous quality). D3 recipe: IQ2_S gate/up layers 0-19, IQ3_S gate/up
layers 20-39, IQ3_XXS down, Q6_K shared/dense, Q8_0 hyper-connections, Q4_K
MTP. Teacher KL on the eval-disjoint 32x512 slice: 0.070220, top-1 90.81%
(previous quality 0.106834; small 0.146756).

### Previous quality release and campaign rerun (2026-12-10..23, archived)

`quality` rows in this historical table refer to the previous quality body,
superseded by D3 on 2026-12-29.

| point | experts | PPL 200x512 (release / campaign) | HS1000 | WG1000 | AIME-30 | MTP n=2 |
|---|---|---:|---:|---:|---:|---:|
| small | top-8 | 9.3012 / - | - | - | 14/30 | 0.575 |
| **small** | **top-12** | **8.6939 / 8.6627** | **80.7% / 80.3%** | **74.3%** (campaign) | **20/30 release; 15/30 strict campaign, 19/30 with 32K extension** | **0.628** |
| small | per-layer 8/16 | 8.5844 / - | - | - | 18/30 | 0.674 |
| previous quality | top-8 | 8.9543 / - | 79.7% | - | 19/30 | 0.686 |
| **previous quality** | **top-12** | **8.4371** | **81.3%** | **73.9%** (2026-12 gate) | 19/30 | **0.652** |
| previous quality | top-16 | 8.4393 / - | - | - | - | - |
| previous quality | per-layer 8/16 | 8.3840 / - | - | - | - | - |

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
| Facet previous quality + Q4 | 25.56 GB | top-12 | 8.7707 | 81.7% | 73.9% | 17/30 |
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
small-MTP-Q4K (23.601 GB) is the zero-core-change shrink; the old
quality-MTP-Q4K candidate is superseded by D3 quality (which already uses a
Q4_K MTP head).

### Stronger gate: D3 quality vs small (2026-12-29)

Full protocol, harness corrections, cap accounting and raw evidence:
[`strong-gate.md`](strong-gate.md),
`results/strong-gate-d3/` and `scripts/strong-gate-d3/`. The previous-quality
2026-12-24..26 gate/audit is archived in
[`strong-gate-previous-quality.md`](strong-gate-previous-quality.md) and
`results/strong-gate/`.

D3 quality was evaluated through Strata `q4_facet` (stock single-pass, top-12,
MTP spec 8, fast RDNA23); small is the frozen Loom cap-extended reference.
Strata's answer-room thinking budget gives D3 zero length caps on
AIME/MATH/GPQA/reasoning/coding/Vision. Extractor salvage was audited
sequentially for D3 (12 MATH items, 5 reasoning items); IFEval had 18
strict-fail capped items rerun at 4096 (12 solved). See
[`strong-gate.md`](strong-gate.md) for the full table and paired statistics.

Exact paired effective comparisons (D3 vs small): AIME +3 items (5/2 flips,
p=.453), MATH +2 (3/1, p=.625), GPQA +16 (21/5, p=.0025), reasoning100 −2
(6/8, p=.79), coding diagnostic −1 (1/2, p=1.0), IFEval strict +3 (37/34,
p=.81), loose +7 (35/28, p=.45), Vision150 effective −6 (1/7, p=.070),
tools state-correct −2 (3/5, p=.73), HellaSwag +13 pt (33/14, p=.0079),
WinoGrande −0.5 pt (78/83, p=.75). D3 leads PPL on all four domains. These
are cross-engine comparisons (D3 Strata, small Loom reference).

The frozen `math-verify` thread bug, extractor misses, coding runner and
tools state caveats are documented in
[`strong-gate-previous-quality.md`](strong-gate-previous-quality.md) and
[`QUALITY-FAILURE-AUDIT.md`](../results/strong-gate/quality-audit/QUALITY-FAILURE-AUDIT.md).
Related historical follow-ups: [`quality-plus.md`](quality-plus.md) (previous
quality partial precision ablation, weights scrubbed), [`overthinking.md`](overthinking.md)
(not default), [`calibration-allocation.md`](calibration-allocation.md)
(calibration/proxy/allocator experiments, previous quality baseline).

## 8. Raw evidence

- Frozen corpora and sets: `eval/` (graders in `eval/graders/`).
- Current D3 strong-gate raw evidence: `results/strong-gate-d3/` and
  `scripts/strong-gate-d3/`; previous-quality stronger gate / audit raw
  evidence: `results/strong-gate/` (historical); calibration, proxy and
  allocation evidence: `results/calibration-allocation/`.
- Historical published results (2026-12 small/previous quality):
  `results/aime30-*.jsonl`, `results/vision150-small-top12.*`,
  `results/hellaswag1000.log`, `results/hs-*.log`, `results/ppl-*.log`,
  `results/2026-12/`.
- 2026-12-21..23 campaign outputs (working archive): `work/facet-finish/eval/aime30/` (PLE repeats),
  `eval/aime30-competitors/`, `eval/confirm100/`,
  `smaller/ppl/`, `smaller/logs/` (shrink/gate/MACaQ),
  `smaller/runtime-ship/`, `smaller/vision/`, `logs/runtime-matrix/`,
  `smaller/bench/` (candidate confirm).
- Metric power/noise analysis (HS/WG item reconstruction and MDE):
  computed from those logs; method in [`metrics.md`](metrics.md) §2.
