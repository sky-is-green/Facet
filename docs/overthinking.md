# Overthinking-marker logit bias (exploratory; not default)

> **Historical (2026-12-29 update):** this experiment used the **previous
> quality** body (superseded by D3 on 2026-12-29; see
> [`strong-gate.md`](strong-gate.md)). The numbers below are archived against
> that previous-quality baseline.

Date: 2026-12-26. This was an exploratory decoding-time experiment on the
released `quality` body, separate from the quantization recipe. It is archived
here because the negative/partial results matter for future proposals; **global
marker bias is not part of the released decoding profile**.

## Setup

A fixed penalty of `-lambda` was applied at every decode step to single-token
overthinking markers (49 of the 50 paper markers tokenize as one Qwen4 token;
`_recheck` splits into two tokens and was skipped). Marker map and bias files:
[`results/strong-gate/overthinking/markers-qwen4.json`](../results/strong-gate/overthinking/markers-qwen4.json)
and `markers-bias-lambda{0.5,1.0,2.0}.json` in the same directory.

Protocol matched the strong-gate reasoning settings: quality body + Q4_G128
PLE table, Loom, `xhigh` thinking, temperature 1.0, top-p 0.95, top-k 20;
IFEval was thinking-off temperature 0.

## Results

### Pilot: 19 selected quality failures (AIME 7 + reasoning100 12, 32K/64K)

| arm | solved | caps | completion tokens | marker count |
|---|---:|---:|---:|---:|
| no-bias control | 4/19 | 11 | 692,909 | 6,789 |
| λ=1.0 | 6/19 | 8 | 634,554 | 3,970 |
| λ=2.0 | **7/19** | 9 | 602,239 | 3,785 |

λ=2.0 vs control: 3 wins / 0 losses (exact two-sided p=0.25). Marker reduction
is large and reliable; accuracy gain is small and not significant.

### Validation 2 (larger / separate sets)

- **Full AIME-30, 32K**: control 22/30 (5 caps) vs λ=2.0 21/30 (4 caps); paired
  1 win / 2 losses (p=1.0). Tokens 347,320 → 336,594; markers 3,359 → 1,988
  (−41%).
- **GPQA quality-failure 37, 32K**: control 6/37 vs λ=2.0 9/37 (17 caps both);
  paired 4 wins / 1 loss (p=0.375). Tokens 684,445 → 663,179; markers
  22,787 → 9,076 (−60%).
- **IFEval full 541 (thinking off, 1024 cap, temp 0)**: baseline strict 435 /
  loose 454; λ=2.0 strict **432** / loose **449** (net −3 strict, −5 loose;
  25 strict losses vs 22 gains). Global bias interferes with non-thinking
  instruction-following.

### Combined with mixed-calibration body

`quality-calibmix` (see [`calibration-allocation.md`](calibration-allocation.md))
plus global λ=2.0 was tested on the 44 quality-plus failure items (AIME 7 +
GPQA 37) at 32K, no `-cmoe`:

| failure set | quality control | λ=2.0 only | calibmix + λ=2.0 |
|---|---:|---:|---:|
| AIME 7 | 1/7 (5 caps) | 2/7 (4 caps) | 2/7 (4 caps) |
| GPQA 37 | 6/37 (17 caps) | **9/37** (17 caps) | 8/37 (16 caps) |
| pooled 44 | 7 | **11** | 10 |

Combined vs λ=2 only: 4 wins / 5 losses (p=1.0); combined vs control: 5 wins /
2 losses (p=0.45). The two lines did not stack.

## Read and status

- Marker bias is excellent at shortening CoT/hesitation markers, but on the
  already-capable `quality` model accuracy effects are small/non-significant
  and global bias costs IFEval.
- **Do not enable it globally or make it part of the release profile.**
- A thinking-only Loom hook could remove the IFEval interference, but it was
  never implemented or validated. Revisit only as an optional profile on
  more-damaged arms or with a model-specific marker list; it is parked.
- Raw results: [`results/strong-gate/overthinking/`](../results/strong-gate/overthinking/).
