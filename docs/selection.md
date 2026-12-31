# How the packages were chosen

This is the decision record behind Facet: what we measured, what we rejected,
and why the packages look the way they do. Facet is a general
**quantization-codebook recipe**; the numbers below are the Qwen4-35B worked
instance. It is deliberately longer than the recipe. For exact build commands
see [`method.md`](method.md), for frozen evaluation protocols see
[`evals.md`](evals.md), for the 12 GB serving profiles see
[`runtime.md`](runtime.md), and for raw summaries see
[`../results/summary.md`](../results/summary.md).

**Update 2026-12-29:** the released **quality** point is now **D3** (see §11
and [`strong-gate.md`](strong-gate.md)); it replaces the previous quality
body. Sections 2-7 below are the historical selection record measured on the
previous quality point; rows are labelled "previous quality" where the
distinction matters. D3 keeps the top-12, Q6_K body/Q5_K embedding, Q4_0_G128
table, F16 projector and 12 GB target, and changes the expert allocation,
teacher imatrix, shared-expert precision and MTP head.

## 0. Objective, envelope and gate

**Objective.** Make the smallest checkpoint possible while measuring
capability loss as finely as possible: preserve the model at tiny sizes. The
recipe chooses codecs/lattices, per-tensor bit allocations, active-expert
budgets, table precision and packaging against measured capability gates, and
pushes size down only where the gate permits. It is not tied to one model:
Qwen4-35B is the first full worked instance.

**Current shipping envelope** (a deployment constraint, not the goal):
sub-12 GB VRAM in the interactive configuration, 32 GB host RAM, and the full
package counted: body + table + vision projector (+ MTP head inside the body).
The 10.56 GB PLE table stays on host/SSD, not VRAM. Speed is measured on one
RX 7900 XT 20 GB card (see [`hardware.md`](hardware.md)); VRAM/RAM and speed
are part of the build, not afterthoughts.

**Quality gate (current, 2026-12-29).** Hard-task capability is the gate;
perplexity is a cheap signal and a debugging aid. The current strong gate
(`strong-gate.md`) covers:

- frozen **HellaSwag 1000** and **WinoGrande 1000**;
- frozen **AIME-30** (25 AIME 2025 + 5 HMMT 2024; 32K, `xhigh`, temp 1.0),
  **MATH-500-100**, **GPQA-Diamond 198**, **reasoning100-64K** and
  **IFEval-541**;
- **Vision150** (50 each DocVQA / ChartQA / MMMU) and **tools100** /
  **coding25** diagnostics;
- four-domain PPL: WikiText-2 test 200x512, C4-val 50x512, GSM8K-train
  50x512 and code-eval 50x512 (Strata teacher-forced target log-probs for
  D3; frozen Loom reference for small).

D3 (quality) was evaluated on this gate through Strata; the small column is
the frozen Loom cap-extended reference. The 2026-12 selection record in
sections 2-7 used the earlier 16K/high AIME-30 screen, the 32K 100-item
reasoning confirm and WikiText-2 **train** PPL. Batches are paired at the
task/item level using exact McNemar; PPL comparisons are paired per
512-token chunk.

**Naming.** The base checkpoint is `Qwen/Qwen4-35B-A3B-FP8` with native top-8
(256 routed experts). Facet bakes **12 active experts/token** into the GGUF
metadata and calls the resulting ~4B-active configuration **A4B**. It is the
same 35B weights, not a different pretrained model. The top-8 speed override
remains available.

## 1. Why this recipe exists

The first fixed part of the package was the model shape: 40 trunk layers + 1
MTP block, 256 routed experts, 2048 embedding, shared expert + dense path, one
PLE layer, and a 160,003,584 x 128 n-gram table. The table alone is about half
the package, so the recipe keeps it **full** (not pruned) as a separate
`Q4_0_G128` host/SSD shard (10.56 GB). Keeping the full table avoids row-prune
quality loss and lets the body stay small.

The release recipe then settled as:

| group | D3 quality | small | why |
|---|---|---|---|
| routed experts | IQ2_S gate/up (layers 0-19), IQ3_S gate/up (layers 20-39), IQ3_XXS down | IQ2_XS gate/up, IQ2_S down | importance-aware IQ mix; late gate/up dominates sensitivity (D3 allocation) |
| shared expert | Q6_K | Q8_0 | Q6_K is neutral per byte and frees bytes for late gate/up |
| router | F16 | F16 | tiny and routing-sensitive |
| attention / dense / SSM | Q6_K | Q6_K | body precision is a real lever; Q5/Q4 cost more than they save (§5) |
| hyper-connections | Q8_0 (quantizer floor) | Q6_K | current quantizer Q8_0 floor keeps the fused mixer path |
| token embedding / output head | Q5_K | Q5_K | Q4 costs +1.1% PPL (§5) |
| PLE table | full Q4_0_G128 | full Q4_0_G128 | 10.56 GB host shard; larger precision buys no capability (§3) |
| MTP head | Q4_K | Q8_0 | D3 uses pure Q4_K in-body; small keeps Q8_0 (§6) |
| vision projector | full 27-block F16 (0.90 GB) | full 27-block F16 (0.90 GB) | shared by both points; Q8_0 is a smaller candidate (§6) |

Base weights are the official FP8 model, exported to F16 GGUF; the PLE table
is the full official table. D3 uses a teacher-activation imatrix from an
eval-disjoint 160k-token mixed corpus (`imatrix-teacher.gguf`, 712 entries),
not the legacy neutral WikiText-2 train imatrix; the **tensor-type map plus
teacher imatrix** are the quantization recipe (D3 teacher KL 0.070220 vs
0.106834 for previous quality). Previous sections 2-7 used the legacy imatrix
and previous quality recipe. Early ternary-expert experiments were closed
separately; they are not part of Facet.

## 2. Active experts: top-8 vs top-12 vs per-layer

All arms here are the 2026-12 final release bodies with the PLE table swapped;
PPL is 200x512 train unless noted.

| point | experts | PPL | HS1000 | AIME-30 | MTP n=2 |
|---|---:|---:|---:|---:|---:|
| previous quality | top-8 | 8.9543 | 79.7% | 19/30 | 0.686 |
| **previous quality** | **top-12** | **8.4371** | **81.3%** | 19/30 | 0.652 |
| previous quality | top-16 | 8.4393 | - | - | - |
| previous quality | per-layer 8/16 | 8.3840 | - | - | - |
| small | top-8 | 9.3012 | - | 14/30 | 0.575 |
| **small** | **top-12** | **8.6939** | **80.7%** | **20/30** | 0.628 |
| small | per-layer 8/16 | 8.5844 | - | 18/30 | 0.674 |

D3 keeps top-12; its current release-gate results are in §11 and
[`strong-gate.md`](strong-gate.md).

- **Top-12 is the default.** The small point is particularly sensitive: AIME
  drops from 20/30 to 14/30 at top-8. Top-16 adds nothing over top-12.
- **Per-layer 8/16 is an efficiency option, not the default.** It improves
  PPL and MTP acceptance at the same average expert count, but loses AIME
  items (18/30 vs 20/30 on small) and did not show a capability win.
- Top-12 costs compute, not package bytes: no extra weights are stored.

## 3. PLE precision A/B: keep Q4_G128

Same Facet small body; only `--ple` swapped. PPL is the 20x512 gate; HS/WG are
1000-task gates; AIME-30 is three independent temperature-1.0 runs per table.
Packages include the table and the F16 projector.

| table | total package | PPL 20x512 | HS1000 | WG1000 | AIME-30 (3 runs) |
|---|---:|---:|---:|---:|---:|
| **Q4_G128** | **23.41 GB** | 9.1542 | **80.3%** | **74.3%** | 18, 15, 14 -> **15.67** mean |
| Q8_0 | 34.61 GB | 9.1311 | 80.6% | 73.8% | - |
| BF16 | 53.81 GB | 9.1322 | 80.0% | 73.6% | 20, 16, 16 -> 17.33 mean |

- **PPL does not move** (Q4 9.154 vs Q8 9.131 / BF16 9.132).
- **Paired HS/WG deltas vs Q4 are all noise:** Q4 vs BF16 HS +0.3 pt (7/4
  flips, p=.55), WG +0.7 pt (43/36, p=.50); Q4 vs Q8 HS -0.3 pt (6/9, p=.61),
  WG +0.5 pt (41/36, p=.65). Q4 is numerically best on both.
- **AIME** shows a small BF16-direction trend: BF16 totals +5/90 over three
  AIME-30 runs (+5.6 pts; 6 Q4-only / 11 BF16-only discordant, exact McNemar
  p=.33). The 100-item reasoning confirm reproduces the direction but not
  significance: **Q4 52/100 vs BF16 57/100** (+5 pts; 5 Q4-only / 10
  BF16-only; p=.30). By source: Q4 AIME2025 19, HMMT2024 8, HMMT2025 12,
  MATH500-L5 13; BF16 21, 8, 14, 14. Several flips are formatting/grader noise
  or caps (Q4 22 vs BF16 20 caps).
- **Quality-body PPL** shows the same null result: Q4 8.7707, Q8 8.6952,
  BF16 8.7446.

**Decision:** keep Q4_G128. The 41 GB BF16 table costs 2.3x the total package
for at most a non-significant reasoning trend; the 10.56 GB Q4 table is not
the bottleneck.

## 4. Matched-size competition: PPL rank does not carry the capability gate

Same binary, frozen assets. All arms are ~23.4 GB or ~25.5 GB total (body +
table/projector as shipped). Unsloth arms auto-load their bundled IQ4_NL
table; Facet and ISTA arms use the Facet Q4_G128 table. PPL is the 20x512
screen (matching the matched-size matrix); HS/WG are 1000 tasks; AIME-30 is
one screen run per arm.

| arm | package | experts | PPL 20x512 | HS1000 | WG1000 | AIME-30 |
|---|---:|---:|---:|---:|---:|---:|
| Facet small + Q4 | 23.41 GB | top-12 | 9.1542 | 80.3% | **74.3%** | 15.67 mean (3 runs) |
| Unsloth UD-IQ2_XXS | 23.40 GB | top-8 | **8.2308** | 80.7% | 72.5% | 15/30 |
| ISTA GSQ-RCO IQ2_S + Q4 | 23.95 GB | top-8 | 8.9244 | 81.1% | 71.0% | 16/30 |
| Facet previous quality + Q4 | 25.56 GB | top-12 | 8.7707 | 81.7% | 73.9% | 17/30 |
| Unsloth UD-IQ2_S | 25.54 GB | top-8 | **8.1218** | 81.1% | 73.2% | 17/30 |
| ISTA GSQ-RCO IQ3_XXS + Q4 | 26.10 GB | top-8 | 8.6494 | **83.3%** | 72.7% | **18/30** |

Paired task-level deltas vs the matched Facet point:

- **Unsloth IQ2_XXS vs small:** HS +0.4 pt (p=.62), WG **-1.8 pt** (p=.19),
  AIME 15 vs 15.67 mean.
- **Unsloth IQ2_S vs previous quality:** HS -0.6 pt (p=.47), WG -0.7 pt (p=.64),
  AIME 17 vs 17.
- **ISTA IQ2_S vs small:** HS +0.8 pt (p=.35), WG **-3.3 pt** (p=.013),
  AIME 16 vs 15.67.
- **ISTA IQ3_XXS vs small:** HS **+3.0 pt** (40/10 flips, p=2.4e-5), WG -1.6
  pt (p=.26), AIME 18 vs 15.67. vs previous quality: HS +1.6 pt (p=.029), WG -1.2 pt
  (p=.36), AIME 18 vs 17.

AIME-30 is underpowered: every arm is 15-18/30 within the same 14-18 band as
Facet small repeats; against Facet previous quality all exact McNemar p=1.0. HS/WG are
well-powered for the >2 pt effects that would matter.

**Comparability caveat.** Our local gate is not ISTA's published protocol:
ISTA's card uses their BF16 table, reasoning effort `xhigh`, AIME25 averaged
over 10 runs, GPQA-Diamond and LiveCodeBench v6 over 3 runs, plus
Terminal-Bench 2.1 and DeepSWE 1.1 agentic suites against BF16. We ran their
bodies on our Q4 table with our 16K-capped AIME-30 at `high` and natural
top-8 (ours top-12); matched-top-k HS/WG/AIME and matched-table controls are
not run. Unsloth scalar top-12 PPL exists (20x512: IQ2_XXS 8.1126 vs 8.2308;
IQ2_S 7.9165 vs 8.1218) but no capability gates. The result above therefore
says our small gate did not reproduce their recovery, **not** that Facet's
codebook is superior; see [`codebooks.md`](codebooks.md) and
[`metrics.md`](metrics.md).

**Decision:** keep both Facet points and do not chase Unsloth's PPL lead.
Unsloth has the best PPL at matched size but no HellaSwag, WinoGrande or AIME
win. ISTA IQ3_XXS is the HellaSwag leader (+3.0 over small, p=2.4e-5) while
slightly behind on WinoGrande (ns); IQ2_S loses 3.3 pt WG (p=.013). Benchmarks
disagree with PPL and with each other. This drove the rule: **PPL is a smoke
test; capability is the gate.**

## 5. Matched-byte allocation sweep: where extra bits would go

Recovered 66 GB F16 body, 256-chunk local imatrix, Q4_G128 table, top-12,
40-block research bodies without MTP. The five comparison arms are exactly
**12.695 GB** (+0.671 GB over base-small at 12.024 GB; base-previous-quality is 13.366
GB). PPL is 200x512; HS/WG are 1000 tasks.

| body | PPL 200x512 | HS1000 | WG1000 |
|---|---:|---:|---:|
| base-small | 8.7278 | 80.5% | 74.2% |
| base-previous-quality | **8.4072** | **82.0%** | **75.4%** |
| gate/up-heavy | 8.5401 | 81.1% | 74.4% |
| down-heavy | 8.5726 | **81.6%** | **74.9%** |
| early-20-previous-quality | 8.6521 | 80.5% | 73.3% |
| tail-20-previous-quality | **8.4998** | 81.3% | 73.9% |
| late-down-all | 8.5171 | 81.1% | 74.0% |

Paired PPL changes vs base-small (per-chunk NLL): previous quality -3.67% (t=-9.3),
tail-20 -2.61% (t=-7.9), late-down-all -2.44% (t=-7.4), gate/up-heavy -2.15%
(t=-6.5), down-heavy -1.78% (t=-6.4), early-20 -0.87% (t=-3.4). Capability
deltas vs base-small are all within noise (<=1.2 pt unless noted):
previous quality HS +1.5 pt (p=.040), WG +1.2 (p=.37); down-heavy HS +1.1 (p=.099), WG
+0.7; tail-20 HS +0.8 (p=.18), WG -0.3.

Read:

- **Early layers are the weakest spend** (early-20-previous-quality -0.87% PPL with
  WG -0.9). Extra bits in the last 20 layers or on down projections do more.
- **Tail-20-previous-quality is the PPL-efficient midpoint**: within 1.1% of previous quality's
  PPL at half the extra size. **Down-heavy is the capability-leaning
  midpoint.** No mid-size arm is significantly better than either endpoint.
- Bodies are research probes (no MTP; local quantizer left HC tensors Q8_0 vs
  release Q6_K) and are not shippable packages. Controls still match published
  results within ~0.04 PPL / ~0.7 HS point.

**Decision:** no mid-size package assembled from this sweep; the result maps
future allocation spend (tail/down) and motivates spending shrink savings in
the last 20 layers, not the first 20.

## 6. Shrink sweep: what is safe to give up

Starting from the released small/previous-quality bodies, each lever was measured at
200x512 PPL (HS/WG 1000 where needed):

| lever | result | decision |
|---|---|---|
| body Q5_K / Q4_K | 12.638 / 12.435 GB (-0.216 / -0.419); PPL 8.8028 (+1.62%) / 8.8436 (+2.09%) | reject; Q6_K stays |
| embedding + output head Q4_K | 12.727 GB (-0.127); PPL 8.7616 (+1.14%) | reject; Q5_K stays |
| shared expert + router | only 0.134 + 0.042 GB total; <0.05 GB possible | leave untouched |
| MTP head | see below | **Q4_K adopted for candidates** |
| vision mmproj | see below | **Q8_0 adopted for candidates** |

**MTP head sweep** (fixed 512-token spec prompt, n=2, temp 0):

| body | MTP head | acceptance | decode tok/s | body GB | choice |
|---|---|---:|---:|---:|---|
| small (release) | Q8_0 | 0.5625 (270/480) | 111.9 | 12.854 | release baseline |
| small | Q6_K | 0.5581 | 112.7 | 12.648 | - |
| small | Q5_K | 0.5625 | 111.4 | 12.534 | - |
| **small** | **Q4_K** | **0.5669** (271/478) | 112.7 | **12.427** | **-0.427 GB, chosen** |
| previous quality | F16 | 0.6256 (284/454) | 115.3 | 15.001 | historical baseline |
| **previous quality** | **Q4_K** | **0.6087** (280/460) | 117.3 | **13.769** | old candidate; superseded by D3 |

D3 quality uses the pure Q4_K head in-body and its Strata strong-gate runs
used MTP `--spec 8`; acceptance on this fixed prompt was not separately
recorded.

**Vision projector Q8_0:** exported full 27-block projector is 0.614 GB vs
0.899 GB for F16 (-0.285 GB). Paired frozen 30-item slice (10 each DocVQA /
ChartQA / MMMU): F16 28/30 vs Q8_0 28/30, with two opposing flips; end VRAM
11.1/11.5 GB (F16) vs 10.8/11.3 GB (Q8). Q8_0 adopted in candidates.

**Assembled candidates** (Q4_G128 table 10.560 GB unchanged):

| package | body | mmproj | body+mmproj | + table | vs release small/previous quality |
|---|---:|---:|---:|---:|---:|
| release small + F16 | 12.854 | 0.899 | 13.753 | 24.313 | - |
| **small-MTP-Q4K + Q8** | 12.427 | 0.614 | 13.041 | **23.601** | **-0.712 GB**; core unchanged |
| previous quality + F16 | 15.001 | 0.899 | 15.900 | 26.460 | historical baseline |
| previous quality-MTP-Q4K + Q8 | 13.769 | 0.614 | 14.383 | 24.943 | superseded |

The promoted **D3 quality + F16** package is **26.456 GB** (body 14.996 +
F16 mmproj 0.899 + table 10.560; 4.7 MB smaller than previous quality); D3's
12 GB cache profile is not yet measured.

Runtime peaks with 16K f16 KV, MTP n=2, Q8 mmproj, `-cmoe`: small-MTP-Q4K
at 6912 = **11.2 / 11.7 GB** (87->93 tok/s); previous quality-MTP-Q4K at 6656
= **11.0 / 11.5 GB** (61->63 tok/s, historical; superseded by D3). See
[`runtime.md`](runtime.md).

**Status (2026-12-29):** D3 replaces the previous quality point; the small
point is unchanged. `small-MTP-Q4K` remains an unpromoted shrink candidate;
the previous `quality-MTP-Q4K` candidate is superseded by D3.

## 7. MACaQ follow-up and external comparison

We evaluated Huawei-CSL **MACaQ** (arXiv:2611.10649, `work/MACaQ/`). MACaQ-R
refines native GGUF codes; it is adjacent to our IQ-codec work, not a different
allocation family.

**External pack.** `Qwen4-35B-A3B-MACaQ-R-2.75bit` (23.854 GB, A3B native
top-8, in-file IQ4_NL table 11.520 GB) was loaded in Loom. It is on the same
base model but keeps top-8, so the clean comparator is Unsloth UD-IQ2_XXS
(top-8, bundled IQ4_NL). Both run direct 200x512 PPL on the same binary:

| model | base / top-k | PPL 200x512 train | PPL 200x512 test | HS1000 | WG1000 |
|---|---|---:|---:|---:|---:|
| release small + Q4 | Facet A4B top-12 | 8.6627 | 7.6044 | 80.3% | 74.3% |
| Unsloth UD-IQ2_XXS | A3B top-8 | **7.8096** | - | 80.7%* | 72.5%* |
| MACaQ-R 2.75bit | A3B top-8 | 7.8564 | 7.0096 | **80.6%** | 72.3% |

- Apples-to-apples: MACaQ-R is **+0.60% PPL worse than Unsloth** (+0.45 GB;
  paired t=2.94); HS/WG match Unsloth (806 vs 807, p=1.0; 723 vs 725, p=.93).
  Against Facet release small: HS +0.3 (p=.77), **WG -2.0** (74/94 flips,
  p=.14). Its low absolute PPL vs our top-12 release is the same A3B-vs-Facet
  gap Unsloth shows (-10.9% train; external -9.3% train / -7.8% test), not a
  MACaQ-R capability effect.
- **Checks:** tokenizer token/merge lists match ours and both `qwen4`/`qwen35`
  pretypes map to the same Loom pretokenizer; the table swap and same-base
  Unsloth comparison rule out table/tokenization as the cause of the gap.
- **Expert-swap isolation:** putting our M2 expert tensors into the external
  file raised PPL 7.8564 -> 7.9415 (+1.07%, paired t=4.19); putting their
  refined experts into our M2 body lowered PPL 8.6047 -> 8.4749 (-1.51%,
  t=4.22). Their code refinement is worth ~1-1.5% PPL over our plain-quantized
  experts at the same schedule — real, but far from the 9% base-level gap.


**Code-refinement pilot.** We implemented Hessian-guided VQ refinement on our
early-20 IQ2_XXS/IQ2_XS experts (top-64 experts x layers 0-19, 3840 expert
matrices, calibration from the compact proxy, 4,096 tokens, 1 sweep):
Hessian loss fell 30.0% (0.0951 -> 0.0664, 166M code moves) but **PPL worsened**
(8.8046). This is not a fair MACaQ-R test: their repo defaults are 131,072
calibration tokens, full-model teacher activations and 64 iterations, and
their appendix 0.C reports smaller or format-dependent refinement gains with
imatrix-initialized IQ builds and warns that exact block minimization does not
guarantee better model PPL. Not adopted pending a properly resourced retry;
see [`codebooks.md`](codebooks.md).

**Decision:** no MACaQ-driven change to the package. Keep the release points
and the existing shrink candidate.

## 8. Final package selection (current)

| package | role | status |
|---|---|---|
| Facet-Qwen4-35B-A4B small (12.854 GB body) | published small point | **released**; 24.31 GB package with Q4 table + F16 mmproj |
| Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_S-IQ3_XXS (14.996 GB body) | **current quality point = D3** | **replaces previous quality**; 26.46 GB package (26,455,691,616 B); sha256 `79086648cd68a961d9bb86942edaa26195415c467481ad14a7abfecc3624430f` |
| small-MTP-Q4K + Q8 | zero-core-change shrink | candidate; 23.601 GB; not promoted |
| previous-quality file / quality-MTP-Q4K | archived previous quality | superseded by D3 |

D3 is the new quality checkpoint (2026-12-29); raw evidence is under
`results/strong-gate-d3/` (work archive: `work/facet-capability/` and
`work/facet-finish/`). Looping-layer adapters were evaluated in separate
Scion research (large PPL gains, no AIME gain) and are not part of Facet.

## 9. Reproducibility map

- Build: [`method.md`](method.md) (base export, imatrix, quantize recipes,
  PLE table, MTP head, vision, top-k) + [`recipes/`](../recipes).
- Evaluate: [`evals.md`](evals.md), [`metrics.md`](metrics.md), and frozen
  sets in [`eval/`](../eval). Codebook comparison: [`codebooks.md`](codebooks.md).
- Serve under 12 GB: [`runtime.md`](runtime.md) (Strata
  `./strata-setup --expert-cache 5376`; Loom backup `-cmoe`,
  `MOE_EXPERT_CACHE_MIB`).
- Raw result tables and logs: [`results/summary.md`](../results/summary.md),
  [`benchmark-2026-12.md`](benchmark-2026-12.md), and `results/`.

## 10. 2026-12-24..26 previous-quality strong gate, failure audit and follow-ups (archived)

- **Stronger gate result:** after sequential regrading, extractor salvage and
  cap extensions/reruns for all capped items, `small` and `previous quality` are
  statistically tied on most capability gates (see
  [`strong-gate-previous-quality.md`](strong-gate-previous-quality.md)):
  previous quality kept a numerical edge on AIME (23 vs 20), MATH (100 vs 96), GPQA
  (161 vs 160), PPL and tools state-correct, while small leads Vision by 1
  (143 vs 142) and stored-strict tools; reasoning100 and IFEval strict/loose
  are tied. Exact paired differences are not significant.
- **Decision (archived):** no promotion or release-file change at that time.
  `small` remains the 12.85 GB release point; the previous quality point was
  later superseded by D3 in §11. The corrected tables superseded the earlier
  stored/capped strong-gate tables.
- **Quality-plus precision ablation:** partial failure-only run (weights
  scrubbed) showed precision headroom in the 80 gate/up tensors (44/95 IFEval
  strict failures rescued, 6/16 evaluated AIME+GPQA failures); archived in
  [`quality-plus.md`](quality-plus.md), not a release candidate.
- **Overthinking marker bias:** shortened CoT but did not significantly improve
  accuracy and hurt global IFEval; parked/not default. See
  [`overthinking.md`](overthinking.md).
- **Calibration/allocator:** mixed-domain imatrix gave marginal PPL and a
  modest AIME effective gain (not significant, IFEval tied); adding marker bias
  did not stack. The proxy bake-off found only a modest within-domain signal
  for mixed activation-energy routing, and group-level analysis showed it
  collapsed to routing frequency/layer-depth, could not separate gate/up and
  was anti-aligned with the released bit recipe. No allocator was built; see
  [`calibration-allocation.md`](calibration-allocation.md).
- **Still blocked (at the time):** teacher-relative KL/top-1 vs BF16/FP8
  needed a larger GPU/pod or streaming approval; D3 later measured the local
  32-window teacher slice (0.070220).

## 11. 2026-12-29 D3 promotion to quality

- **D3 recipe:** teacher-activation imatrix from the F16/FP8 teacher pass
  over 131,072 disjoint calibration tokens; gate/up IQ2_S on layers 0-19,
  IQ3_S on layers 20-39, IQ3_XXS down, Q6_K shared/dense, Q8_0
  hyper-connections, Q4_K MTP. Core 14,510,429,472 B; body 14,996,171,104 B;
  package 26,455,691,616 B with the released table and F16 projector
  (4,734,976 B smaller than previous quality).
- **Selection:** exact-budget DP over measured per-tensor/quartile
  sensitivities chose D3; D3 beat equal-byte D4 (KL 0.070699) and E
  (0.071125) and had the best teacher KL 0.070220/top-1 90.81% vs previous
  quality 0.106834 and small 0.146756.
- **Strong gate (Strata, GPU1):** D3 scored AIME-30 23/30 (0 caps), MATH-500
  98/100 audited, GPQA-Diamond 176/198 (0 caps), reasoning100 86/100, IFEval
  82.81%/86.32% cap-extended (448/467), Vision150 137/150 (0 caps), HS 82.2%,
  WG 73.8%, PPL 7.3003/12.4539/1.5865/1.6072; coding25 8/25 language-aware
  diagnostic, tools100 73/100 state-correct. Full table and caveats in
  [`strong-gate.md`](strong-gate.md).
- **Decision:** D3 replaces the previous quality checkpoint as `quality`;
  small is unchanged. Previous quality measurements and the
  quality-plus/overthinking/calibration ablations remain archived as
  historical records. No changes to scoring protocols or frozen assets.


## 12. 2026-12-30..31 small-refresh candidates (not promoted)

Two small-point candidates were tested through the full Strata strong gate
(same protocol as D3; frozen Loom small reference and D3 compared alongside):

| gate | small-tail20 | small-D1 | current small (Loom ref) | D3 quality |
|---|---:|---:|---:|---:|
| PPL test / C4 / GSM8K-train / code-eval | 7.5582 / 12.9291 / 1.6314 / 1.6236 | 7.5683 / 12.9056 / 1.6338 / 1.6265 | 7.6044 / 13.0761 / 1.7187 / 1.6309 | 7.3003 / 12.4539 / 1.5865 / 1.6072 |
| HS / WG 1000 | 81.6% / 74.0% | 81.1% / 73.0% | 80.3% / 74.3% | 82.2% / 73.8% |
| AIME-30 | 18/30 raw | 22/30 raw | 20/30 cap-ext | 23/30 |
| MATH-500-100 | 99/100 | 98/100 | 96/100 | 98/100 |
| GPQA-198 | 169/198 | 166/198 | 160/198 cap-ext | 176/198 |
| reasoning100 | 84/100 | 87/100 | 88/100 cap-ext | 86/100 |
| IFEval strict / loose | 433/457 | 444/462 | 445/460 | 448/467 |
| Vision150 | 139/150 | 135/150 | 143/150 cap-ext | 137/150 |
| tools strict / state-correct | 58 / 75 | 57 / 72 | 62 / 75 | 53 / 73 |
| coding frozen / language-aware | 5 / 7 | 5 / 6 | 4 / 9 cap-ext | 7 / 8 |

- **tail20** (`small-tail20-gateupS-MTPQ4K`: teacher imatrix, gate/up IQ2_S
  layers 20-39, shared Q8_0, pure Q4_K MTP; body 12,845,607,264 B; package
  24,305,127,776 B with table + F16 projector): all paired tests vs current
  small are non-significant after salvage/cap correction; mixed numerically,
  8.2 MB smaller.
- **D1** (`small-D1-MTPQ4K`: teacher imatrix, gate/up IQ2_S layers 18-39,
  shared Q6_K, pure Q4_K MTP; body 12,848,687,456 B; package 24,308,207,968 B):
  mixed, with a significant Vision150 regression vs small (135 vs 143
  cap-extended, 0/8 flips, p=.0078).
- **Decision:** neither replaces current small. tail20 is the better of the
  two; D1 is not promoted. Details and audits:
  [`research/2026-12-session-report.md`](research/2026-12-session-report.md),
  raw evidence [`../results/small-refresh-2026-12/`](../results/small-refresh-2026-12/).
  Next low-risk small option: validate the Q8 projector on full Vision150 for
  the zero-core-change `small-MTP-Q4K + Q8` shrink (23.601 GB package).
