# Codebook comparison: Facet, ISTA GSQ-RCO, Huawei MACaQ-R

Facet is one recipe in a wider codebook/quantization landscape. This file
compares our method against the two published codebook lines we benchmarked
against, from their own documentation and papers, and records what we should
borrow or test next.

Primary sources read for this comparison:

- **ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-GGUF` model card**
  ([HF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)), the GSQ
  paper ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)), the RCO paper
  ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)), the RCO reference
  repo, and the released per-tensor `rco-allocation.txt` maps.
- **Huawei-CSL MACaQ** repo ([GitHub](https://github.com/huawei-csl/MACaQ),
  cloned at `work/MACaQ`), `llamacpp/README.md`, the MACaQ paper
  ([arXiv:2611.10649](https://arxiv.org/abs/2611.10649), AAAI'27) and its
  appendix 0.C, and the released Qwen4-35B-A3B MACaQ-R 2.75-bit pack
  ([HF](https://huggingface.co/huawei-csl/Qwen4-35B-A3B-MACaQ-R-2.75bit-GGUF)).
- **Unsloth** is included as an empirical GGUF comparator from our scorecard,
  not as a documented codebook algorithm here.

## 1. Side-by-side

| aspect | Facet | ISTA GSQ-RCO | Huawei MACaQ / MACaQ-R |
|---|---|---|---|
| codec family | llama.cpp IQ2/IQ3 expert codecs + K-quant body; fixed native GGUF formats | GSQ: learned scalar grids (Gumbel-Softmax on grid assignments + scales), deployable in scalar GGUF formats; IQ builds use IQ codecs, K builds use scalar types | MXFP4 W4A4: per-channel online scale (alpha=0.75), 32-block Hadamard, Hessian-weighted E8M0 exponent screen, Flip-Refinement; MACaQ-R refines existing GGUF codes (K-quants + IQ2/IQ3/IQ4 VQ) in place |
| allocation decision | hand-built per-group maps + measured allocation/shrink sweeps; experts head-to-tail allocation tested; dense/attention/emb/head kept fixed in release | RCO gradient search assigns one type per tensor under exact size budget (161 choices in IQ builds: experts per layer/projection + explicit dense/attention/head ladders); down projections get more bits at every size | no allocation change; refine codes within existing block scales and tensor formats |
| calibration | 256-chunk WikiText-2 train imatrix (neutral -0.017 PPL); maps mostly hand-chosen from sweeps | BF16 checkpoint teacher + model-generated calibration; GSQ/RCO optimization uses calibration loss | Hessian from calibration activations; paper uses 2e5-2e6 tokens (W4A4 experiments); MACaQ-R repo defaults 131,072 calibration tokens / 64 iterations; MoE coverage policy with router-weighted fallback for missed experts; evaluation text kept separate from calibration |
| PLE table | full 160M-row table as separate `Q4_0_G128` custom-shard, 10.56 GB; requires Loom fork | full table as standard separate GGUF: BF16 40.96 GB (used for all card results), Q8_0 21.76 GB (not benchmarked); standard llama.cpp/Strata | Qwen4 packs embed an IQ4_NL table (11.52 GB in the 2.75-bit pack), total 23.854 GB; standard llama.cpp |
| token embedding / head | Q5_K token embedding and Q5_K output head | token embedding kept BF16 (1.02 GB, system memory, outside budget); output head quantized per tensor (e.g. Q5_K-Q6_K) | Qwen4 2.75 pack: IQ4_NL token embedding, Q6_K output head (from our inspection) |
| MTP | official MTP head: F16 (quality) / Q8_0 (small release); Q4_K in shrink candidates | official 2026-12-07 MTP head quantized Q4_K (indexer projections BF16); not counted in bpw | Qwen4 pack includes MTP in file; standard llama.cpp optional use |
| card evaluation | HS/WG1000, AIME-30 (16K cap/high), 100-item reasoning, Vision150, Tier-A campaign (small only); PPL 20/200x512 | **AIME25 avg@10, GPQA-Diamond n=3, LiveCodeBench v6 n=3, Terminal-Bench 2.1 (89 tasks, 1 seed), DeepSWE 1.1 (113 tasks, 1 seed) at `xhigh`**, vs BF16 base; reports task average and recovery | WikiText-2 and C4 PPL at context 2048; IFEval strict and MATH-500 avg@10 with ±SE; **KL divergence to FP16** as headline size/quality axis; notes multiple-choice QA limitations |
| published result | release small PPL 8.6939 (200x512) / 8.6627 campaign, HS 80.3/WG 74.3, AIME 15/30 strict + 19/30 with 32K ext; quality PPL 8.4371/HS 81.3/AIME 19-30; Vision150 131/150 F16 | IQ2_S 2.75 bpw / 11.88 GB GPU: task avg 72.31 = 95.3% of BF16 75.91; IQ3_XXS 3.25 bpw / 14.03 GB: 76.08 = 100.2% of BF16; Q3_K recommended scalar point | Qwen4 Q4 35.18 GB, 3-bit 24.98 GB, 2.75-bit 23.85 GB; Qwen3.6 Q4_K_XL KL 0.015731 (Unsloth) vs 0.013367 (MACaQ-R) at same 22.36 GB |
| runtime portability | body/projector/MTP standard GGUF, but table is a custom type 147 with `--ple`; needs Loom build | standard GGUF with `--ple` or linked table file; standard llama.cpp with Qwen4 support (Strata optional) | standard llama.cpp compatible (MACaQ-R output); full MACaQ W4A4 needs its kernel/runtime path |

## 2. ISTA GSQ-RCO: what their docs show

**Method.** GSQ learns per-coordinate grid assignments and per-group scales
with a Gumbel-Softmax relaxation; it gets scalar codecs close to vector
quality at 2-3 bits while staying in standard scalar formats. RCO turns
per-tensor type assignment into a budget-constrained search on a smooth
Riemannian manifold in logit space, with an exact multiple-choice knapsack
step, minimizing task loss under a size constraint. The released allocation
files list one type per tensor (911 tensors including MTP).

**Allocation.** IQ builds search separately over dense tensors (IQ4_XS/Q4_K/
Q5_K/Q6_K/Q8_0) and routed experts (Q1_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/
IQ3_XXS/IQ3_S). Down projections get more bits than gate/up at every size.
K builds use only scalar types; attention projections are fixed at Q8_0 and
the experts draw from Q2_0/Q2_K/Q3_K/IQ4_XS/Q4_K/Q5_K. Shared experts and
hyper-connection tensors are Q8_0.

**Their results.** With BF16 base as teacher, the five-benchmark task average
(base 75.91) is 72.31 for IQ2_S (95.3% recovery, 11.88 GB GPU), 76.08 for
IQ3_XXS (100.2%, 14.03 GB), and 96-100.6% for K builds on their four/five-task
sets. Their card recommends Q3_K as the practical scalar balance, with IQ2_S
as the smallest build; IQ3XXS and IQ3_S are within noise on the five-task
average.

**What this means for us.**

- Our hand-built maps already follow their main empirical rule (down > gate/up,
  experts much lower than dense), and our matched-byte allocation sweep found
  the same tail/down direction. But we did **not** search attention/dense/
  output-head types per tensor, nor keep token embedding exact. Those are open
  levers for our codebook.
- Their evaluation is far stronger than our gate: repeated generation-based
  benchmarks, explicit `xhigh` effort, agentic coding benchmarks, and recovery
  relative to BF16. Our "PPL does not predict capability" conclusion is
  consistent with their data, not a refutation of their methods. We should not
  rank our package above their IQ3_XXS from our 30-item AIME screen and
  HS/WG alone.
- Standard runtime and table choices are different tradeoffs: keeping the
  token embedding BF16 and using a BF16/Q8_0 table costs disk/RAM but avoids
  custom runtime dependencies (their table is a separate GGUF; ours is a
  custom type in Loom). Our Q4 table saves ~0.96 GB vs IQ4_NL and ~10-30 GB vs
  their tables, at the cost of a custom engine.

## 3. Huawei MACaQ / MACaQ-R: what their docs show

**MACaQ method.** Per linear layer, apply a per-channel balance `D` and a
32-point block-Hadamard `B` online to activations and offline to weights;
quantize to MXFP4 with E8M0 block scales; choose each block exponent from
offset {-1, 0, +1} by Hessian-weighted rounding error; then Flip-Refinement
greedily moves individual FP4 codes to adjacent levels using a ridge-regularized
input Hessian (`lambda=1.0`, `alpha=0.75`). The layer-local design lets one
layer be calibrated/quantized at a time with low memory. Paper experiments
use 200k calibration tokens and 128 flips for fairness; quality plateaus
around 2M tokens / 512 flips. This is W4A4 full activation+weight
quantization and needs their inference kernels.

**MACaQ-R.** Refines codes in an existing standard GGUF while keeping formats
and scales. README defaults: 64 refinement iterations, 131,072 calibration
tokens, original HF checkpoint plus matching F16 teacher GGUF, evaluation text
kept separate; `--parse-special` for chat/tool calibration markers. MoE
quantization uses native routed activations with a router-weighted fallback
for experts missed by hard routing (`min-expert-tokens`). README describes
K-quant refinement (Q4_K/Q5_K/Q6_K); the code/refine path and appendix 0.C also
cover IQ2/IQ3/IQ4 VQ formats (the Qwen4 2.75-bit pack uses those). Repo
`--vq-sweeps` default 2 and recommends 4-8 for better quality at same size.

**Their evidence and caution.**

- Paper Table 1: W4A4 PPL on WikiText-2 and C4 (context 2048), showing modest
  PPL deltas at huge speedups. Table 2: IFEval strict and MATH-500 average@10
  with ±SE; e.g. Qwen3.5-35B-A3B FP16 vs MACaQ: IFEval 85.29±.25 vs 85.42±.40;
  MATH500 99.38±.06 vs 98.90±.09. They explicitly say generative benchmarks
  expose error accumulation and avoid multiple-choice QA limits.
- **KL to FP16 is their headline size-quality metric** (e.g. Qwen3.6-35B-A3B
  Q4_K_XL 22.36 GB: Unsloth 0.015731 vs MACaQ-R 0.013367).
- Appendix 0.C (block VQ refinement): on Qwen3-4B plain IQ3_S,
  WikiText-2 PPL falls 13.06 -> 11.81 with codes-only block refinement
  (vs 12.31 scalar flips, 11.83 imatrix init alone). With an imatrix, gains
  shrink or vary: IQ3_S 11.83 -> 11.88 is not better, IQ3_XXS 13.09 -> 12.64
  is better; scale refinement does not beat codes-only in their 4B tests.
  They explicitly warn that **exact block minimization does not guarantee
  better model perplexity** and recommend codes-only refinement.

**Our MACaQ-R pilot vs their setup.**

- Our pilot refined only early-20 layers, top-64 routed experts, gate/up/down
  (3,840 expert matrices) with proxy activations, 4,096 calibration tokens
  (8x512), 1 sweep, codes only. Hessian loss fell 30.0% but PPL rose +0.55%.
- Their default refinement uses 131,072 calibration tokens (32x ours), full
  teacher activations/coverage, all layers/experts, 64 iterations. The paper's
  appendix shows imatrix-initialized IQ builds have smaller and format-dependent
  refinement gains, and that local Hessian improvement can fail to improve PPL.
  Our negative result therefore does **not** invalidate MACaQ-R; it mostly
  confirms their caveat and is under-resourced.
- The released Qwen4 2.75-bit MACaQ-R pack loads via standard llama.cpp with
  an in-file IQ4_NL PLE table. In our direct comparison it was +0.60% worse
  PPL than Unsloth UD-IQ2_XXS at top-8, matched HS/WG, and its refined experts
  were worth ~1-1.5% PPL over our plain-quantized experts in swap tests.

## 4. Gaps in our recipe/documentation these comparisons exposed

1. **No KL/top-1 vs a teacher.** MACaQ makes KL to FP16 a first-class metric;
   ISTA reports recovery against BF16. We have no teacher-relative likelihood
   at all.
2. **No out-of-distribution PPL and a calibration/eval overlap.** Our imatrix
   comes from WikiText-2 train, the same file used for PPL; MACaQ evaluates
   WikiText-2 and C4 and separates calibration/eval text.
3. **Wrong effort/cap/protocol for external comparison.** ISTA uses `xhigh`,
   repeated runs (AIME25 x10, GPQA/LCB x3), agentic suites, and their own
   BF16 table. Our AIME-30 uses 16K caps, `high` effort, one run per competitor,
   and our Q4 table on their bodies. Our numbers are not directly comparable to
   their card; we must either match their protocol or label the comparison
   directional only.
4. **Matched active experts and table missing.** Facet top-12 vs competitor
   top-8; ISTA card uses BF16 table; our PLE A/B says table precision likely
   small, but the confound should be closed, not assumed away.
5. **Search scope narrower than RCO.** We search expert allocations by hand
   groups; ISTA searches all tensor types under a budget including attention,
   dense and head. We have not tested BF16 token embedding or a per-tensor
   dense ladder.
6. **Calibration scale/coverage for quantization and refinement.** Our
   MACaQ-R pilot used 4k tokens, early-20 layers and top-64 experts; a fair
   retry needs full-model teacher activations and ~131k calibration tokens (or
   a justified smaller budget), plus code-only sweep and KL/PPL gates. More
   generally, our imatrix uses one plain-text WikiText-2 corpus and we never
   checked MoE expert coverage; MACaQ explicitly tracks router-weighted
   coverage for experts missed by hard routing, and their calibration
   generators cover multilingual prose, code, structured records and chat
   markers. Our calibration corpus should be diversified and its expert/token
   coverage reported.
7. **No standard-codebook/portability comparison.** Our Q4_G128 table is a
   custom Loom type; ISTA/MACaQ ship standard GGUF quants. If we want external
   tool compatibility, evaluate a standard table route (IQ4_NL/Q8_0/BF16) or
   upstream our type.
8. **Metric suite too narrow.** We should add the Tier 1/2 metrics in
   [`metrics.md`](metrics.md): KL/top-1 and domain PPL, IFEval, MATH-500,
   GPQA-Diamond/LiveCodeBench or agentic tasks, plus uncapped/`xhigh` repeated
   reasoning runs.

## 5. What to borrow into the Facet recipe

| borrow from | concrete change | priority |
|---|---|---|
| MACaQ paper | **KL to BF16/FP8 teacher** + top-1 agreement on held-out text, reported in mean/p95; use as the primary compression-quality curve | **P0** |
| MACaQ paper | WikiText-2 **and C4/domain** PPL; keep calibration text strictly separate from all evaluation sets | **P0** |
| ISTA card / MACaQ | generation benchmarks with repeats: AIME/HMMT at `xhigh` and no low cap, MATH-500, IFEval, LiveCodeBench/GPQA (and later agentic); report mean ± SE and recovery vs BF16 | **P0/P1** |
| ISTA card | per-tensor search over dense/attention/output-head as well as experts under an exact size budget (RCO-style), instead of hand-built maps; test BF16 token embedding | **P1 research** |
| MACaQ-R docs | if retrying refinement: teacher HF activations, full layer/expert coverage, ~131k calibration tokens, 64 iterations, separate eval, report Hessian loss **and** PPL/KL | **P1** |
| MACaQ/GSQ docs | diversify calibration/coverage: multilingual/code/structured/chat templates; report per-expert token coverage and use router-weighted fallback for missed experts | **P1** |
| ISTA card | standard-runtime/scalar K-build comparison and BF16/Q8 table controls; report portability alongside size/VRAM | **P1/P2** |
| MACaQ/ISTA | publish raw JSONL plus protocol/effort/cap/repeat counts for every benchmark; report caps separately from wrong answers | **P0/P1** |

The key lesson is not that one codebook beats another. It is that ISTA and
MACaQ both measure quantization damage with **teacher-relative or generative
batteries**, while our current gate relies on PPL and two multiple-choice
screens that we now know are coarse. Our packaging and 12 GB runtime work is
strong; the next iteration of the recipe should inherit the stronger
evaluation stack and, where possible, automatic per-tensor search.
