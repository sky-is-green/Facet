# Overthinking logit-bias experiments on released quality (2026-12-26)

> **Archived (2026-12-29):** this evidence covers the **previous quality**
> body (`quality-IQ2_S-IQ3_XXS.gguf`), superseded by D3. Current D3 strong-gate
> evidence is in [`../../strong-gate-d3/`](../../strong-gate-d3/), with protocol
> and results in [`../../../docs/strong-gate.md`](../../../docs/strong-gate.md)
> and the archived comparison in
> [`../../../docs/strong-gate-previous-quality.md`](../../../docs/strong-gate-previous-quality.md).

Protocol: quality body 15.00GB + Q4_G128 table, Loom, xhigh thinking, temp 1.0,
top-p .95, top-k 20 unless noted. Bias: -lambda on 49/50 paper overthinking
markers that tokenize as single Qwen4 tokens with leading space (`_recheck`
splits into 2 tokens and is skipped); applied globally at every decode step.

## Pilot: quality failure items (AIME 7 + reasoning100 12)

| arm | solved /19 | caps | total completion tokens | marker count |
|---|---:|---:|---:|---:|
| no-bias control | 4 | 11 | 692,909 | 6,789 |
| λ=1.0 | 6 | 8 | 634,554 | 3,970 |
| λ=2.0 | 7 | 9 | 602,239 | 3,785 |

Paired vs control: λ=1 3 wins/1 loss (p=0.625); λ=2 3 wins/0 losses (p=0.25).

## Validation 2 (larger / non-pilot-set checks)

- Full AIME-30 32K: control 22/30 (5 caps) vs λ=2 21/30 (4 caps); paired 1 win/2 losses, p=1.0. Tokens 347,320 vs 336,594; markers 3,359 vs 1,988 (-41%).
- GPQA quality-failure 37 items 32K: control 6/37 vs λ=2 9/37; paired 4 wins/1 loss, p=0.375. Both 17 caps; tokens 684,445 vs 663,179; markers 22,787 vs 9,076 (-60%).
- IFEval full 541 (thinking off, 1024 cap, temp 0): λ=2 strict 432/541 (79.85%) vs baseline 435/541 (80.41%); loose 449/541 (82.99%) vs 454/541 (83.92%). Strict flips: 25 lost / 22 gained; net -3 strict, -5 loose.

## Read

Marker bias reliably reduces hesitation markers and CoT tokens; on quality
(it is not an extremely damaged model) accuracy effect is small and not
statistically significant; global bias gives a slight IFEval regression
(interference with non-thinking instruction-following). Not suitable as a
global default. Candidate next steps: thinking-only bias in Loom, test on more
aggressively quantized small, or park as optional profile and
switch to capability-based allocation/calibration.
