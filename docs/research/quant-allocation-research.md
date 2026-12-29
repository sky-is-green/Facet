# Facet precision allocation — literature crawl and proposed method (2026-12-26)

**Historical (2026-12-26):** the allocation experiments discussed here used
the **previous quality** body (IQ2_S/IQ3_XXS), superseded by D3 on 2026-12-29;
current quality results are in [`../strong-gate.md`](../strong-gate.md).

Search sources: arXiv API (24 queries, ~270 hits), selected abstracts/PDFs.
Crawl artifacts in this directory: `arxiv-crawl.json`, `arxiv-crawl2.json`,
`selected-abstracts.json`, PDFs/texts for RCO, RTAQ, Fisher allocation,
calibration-length study.

## Why RCO/GSQ are not the ceiling

- **RCO** (`2605.00649`, *Model Compression with Exact Budget Constraints via
  Riemannian Manifolds*) solves the budget feasibility problem well: exact
  expected budget, Gumbel-STE, DP feasibility, no Lagrange hyperparameters.
  But its objective is a generic calibration KL, and the paper itself reports
  the capability trade-off follows the calibration domain: coding-calibrated
  variants lose general knowledge, general-calibrated variants lose coding.
  In MoE it ties gate/up/down to one expert bitwidth (one type per tensor).
  Its limitation section says preserved capabilities follow the calibration
  domain.
- **GSQ** (`2604.18556`, *GSQ: Highly-Accurate Low-Precision Scalar
  Quantization...*) improves the per-tensor codebook/grid and scales to MoE,
  but does not solve capability-aware allocation across groups.
- Our own result adds a concrete counterexample to generic calibration: the
  same previous-quality body with gate/up `IQ2_S -> IQ3_XXS` flipped 44/95
  previously failed IFEval prompts to strict pass and several AIME/GPQA
  failures, while the PPL imatrix was neutral. Calibration/objective, not just
  codebook, is the missing axis.

## What the crawl found

### 1. Scalar sensitivity / reconstruction proxies are unreliable for capability

- *Component Type, Not Reconstruction Error, Predicts Attention Quantization
  Sensitivity* (`2609.26173`): 3,808 measurements across nine models; within a
  component type, reconstruction error explains <10% of variance in perplexity
  sensitivity in 27/36 RTN cases (median R^2=.044); component type and layer
  identity explain more; V projections dominate in 7/9 models.
- *Beyond Scalar Sensitivity: Activation-Aware Mixed-Precision LLM
  Quantization with Cross-Layer Refinement* (`2609.25916`, CASA): proves a
  scalar Hessian proxy has multiplicative distortion up to sqrt(cond(A)cond(B));
  replaces it with Kronecker-factored activation-aware sensitivity, then a
  cross-layer local search on end-to-end model loss. Gains track module
  condition number at <3 bpw.
- *Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware
  LLM Quantization* (`2607.00908`, TASA): calls out the "Perplexity Illusion" —
  layers ranked important by PPL have Kendall tau ~0 with layers important for
  complex reasoning. Proposes task-aware calibration mixture + gradient-trace
  alignment; 3.5-bit can match 4-bit baselines. Using target-only calibration
  alone degrades performance; general + target mixture stabilizes it.
- *Task-Phase-Conditioned Expert Routing Is Not a Reliable Proxy for
  Quantization Sensitivity in MoE FFN Tensors* (`2610.20826`): routing
  entropy/CV/phase-fragility scores did not beat uniform and random allocation
  in a Qwen3.6-35B-A3B study; routing behaviour is an unvalidated proxy.
- *What to Protect When You Quantize a Mixture of Experts* (`2612.13752`,
  nine families, 485k tokens): full-precision routing recovers 8-17% of
  quantization damage at shipped depth, but routing-flip protection is
  mispriced; per-token oracle routing removes 98.6-99.9% of damage. For much of
  shipped depth, expert damage behaves like wrong per-token routing decisions,
  not lost capacity; spend on uniform expert precision and treat the router
  differently only past the cliff.

### 2. Capability-aware calibration and sensitivity signals that do correlate

- *Preserving LLM Capabilities through Calibration Data Curation* (`2510.10618`,
  COLA): calibration representativeness/diversity in activation space matters
  for preserving math and code.
- *Does Three-Bit Quantization Make Reasoning Models Think Longer? It Depends
  on the Calibration Data* (`2612.01177`): calibrating Qwen3-4B on WikiText
  instead of self-generated reasoning traces lengthened solved problems
  56.4-86.5% and increased loops/truncation; self traces changed length
  -8.2% to +12.5%; 25% self traces kept length within 8%. WikiText PPL ranked
  the length-inflated models best — PPL was blind to it.
- *RTAQ: Reasoning Termination-Aware Quantization for MoE* (`2611.37751`):
  near-2-bit collapse on AIME is largely failure to emit `</think>`; ~2% of
  routed experts are consistently selected at the end-of-thinking position and
  are missed by generic sensitivity metrics; protecting them at higher bits
  within a 2.0-bit average preserves 94-98% of full-precision AIME.
- *You Had One Job: Per-Task Quantization Using LLMs' Hidden Representations*
  (`2511.06516`, TAQ): small unlabeled task prompts; hidden-representation and
  output sensitivity (TAQ-KL) can be used to allocate per task.
- *LLMGD: Compressing LLMs with Layerwise Geodesic Distances* (`2612.09079`):
  forward-only sensitivity from the geometry of the whole calibration
  population (SPD precision matrices / Riemannian distance) matches best of
  nine criteria including Hessian/Fisher/gradient methods; keeping four
  LLMGD-selected layers in FP16 recovers most INT4 math accuracy.
- *Closed-Form Fisher-Guided Compression-Rate Allocation* (`2611.35589`):
  single-backward empirical Fisher scores; mixed-precision Fisher allocation
  rescues 3-bit LLaMA-3 reasoning (near-chance to +10.8 zero-shot points).
- *Fisher-Hessian Based Mixed-Format Quantization* (`2612.20546`) and
  *FAMPWQ* (`2608.24945`): Fisher/Hessian-sensitive format and bit allocation.
- *BitsMoE: Cost-Aware Bit Allocation in Spectral Space* (`2606.00079`):
  shared-basis spectral decomposition + factorized cost model (spectral,
  activation, bitwidth) + ILP; micro-expert granularity.
- *NatScale: Beyond Expert Rankings* (`2610.20353`): contrast-calibrated
  gradient weights + joint gate/up/down output error + spectral prior;
  minimizes KL and improves top-token agreement.
- *AlphaQ: Calibration-Free Bit Allocation for MoE* (`2606.04980`):
  heavy-tailed spectral regularisation (HT-SR) ranks experts without
  calibration data; near-FP accuracy on Qwen1.5-MoE at 3.5-bit average.
- *FEED: No Expert Left Behind* (`2612.29854`): router differences synthesize
  calibration tokens and cover starved experts; improves W3 OOD.
- *Q-Strata* (`2608.30564`): hierarchical MoE allocation; inner Pareto frontier
  per block, outer model-level objective on the assembled quantized model.
- *CoopQ* (`2509.15455`): Shapley cooperative-game inter-layer sensitivities;
  bit allocation as binary quadratic optimization.
- *Q-Palette* (`2509.20214`) / *BAQ* (`2506.05664`) / *Q-PACE* (`2610.09183`)
  / *TileQuant* (`2611.07217`) / *AlignQuant* (`2610.07457`) / *MXSens*
  (`2607.17733`): fractional-bit codecs, closed-form Hessian bit allocation,
  phase-aware tile calibration, tile-level precision.
- *MoPEQ* (`2509.02512`): per-expert Hessian-trace allocation budgets.
- *The Calibration Forward Is Part of the Artifact* (`2612.26652`): PTQ is
  nondeterministic / execution-sensitive; calibration stream and execution
  protocol must be treated as part of the recipe (relevant for reproducible
  imatrix/quantization).

## Proposed better method: capability-profiled, termination-aware allocation

Not another single scalar metric. Keep RCO's exact-budget manifold / DP or a
simple exact knapsack as the solver, but replace its objective, calibration,
and sensitivity estimation:

1. **Capability calibration bank (disjoint from all eval sets).**
   Build ~100k-200k tokens across buckets: general prose, chat/instructions
   (with format constraints and closing markers), math/reasoning traces,
   code, structured/tool traces, vision instructions. Include model-generated
   long-CoT traces (teacher model or quality-plus) and explicit `</think>` /
   answer-format / EOS positions. Keep a held-out calibration split by bucket.
2. **Per-group capability sensitivity matrix, not one scalar.**
   For each candidate group g (routed expert gate/up/down per layer; optionally
   shared/dense/attention/head; eventually tiles or expert subsets), estimate
   predicted damage for each capability c and precision option k using:
   - activation-weighted Kronecker Hessian / Fisher on capability tokens
     (CASA / closed-form Fisher style),
   - forward-only population geometry (LLMGD) or gradient-trace alignment
     (TASA) as a second cheap signal, and
   - a separate termination/format score at closing tokens (RTAQ-style).
   Do not use routing frequency alone; use it only for coverage diagnostics
   and FEED-style synthetic calibration of starved experts.
3. **Risk-averse allocation under exact byte budget.**
   Optimize a capability vector, e.g. maximize minimum retention across
   buckets with penalties on end-of-thinking/format failure, rather than
   minimizing average PPL/KL. Solve with RCO-style exact-budget optimizer,
   hierarchical Pareto (Q-Strata), or integer DP/knapsack; add a local search
   on a small assembled-model loss to capture inter-layer coupling (CASA/Q-
   Strata). Do not tie gate/up/down bits if we can afford separate choices;
   include attention/dense candidates rather than fixing them arbitrarily.
4. **Cheap validation ladder, full gate only at the end.**
   - Tier 0: held-out calibration KL/top-1 per capability + closing-token
     margin; require all buckets under tolerance.
   - Tier 1: tiny fixed capability micro-gate (e.g. 10-20 items/bucket,
     deterministic + repetition/termination check) only for shortlisted
     allocations.
   - Tier 2: full strong gate for the final candidate(s) only.
   Keep the gate frozen and evaluation items strictly out of calibration.
   Use existing quality-vs-quality-plus failure flips (215 labelled failure
   items; IFEval 44/95 strict etc.) as a held-out validation set for the
   predictor.

## Immediate cheap experiments on Facet

1. **Re-calibrate, don't add bits first.** Build a multi-domain imatrix
   (general + chat/instructions + math/code + self-generated CoT traces,
   ~100-200k tokens, held out from evaluation) and re-quantize the same quality
   recipe. Compare on the quality failure set and AIME/IFEval caps. This tests
   the calibration lever directly and is much cheaper than full gate.
2. **Termination/format expert profiling.** Capture routed expert ids and
   activations at `</think>`/answer/format closing positions on a few thousand
   self-generated reasoning traces; rank layers/tensors/groups. Compare with
   full-gate flips; check whether gate/up upgrade's effect is concentrated in
   these groups.
3. **Proxy bake-off on existing labels.** Compare scalar Hessian trace vs
   Kronecker activation Hessian vs LLMGD-style forward geometry vs Fisher
   gradient trace vs termination score using the 215 quality-plus failure
   labels (or a stratified sample); measure AUC/rank correlation with actual
   flips before building a full allocator.
4. Only if proxy predicts flips: run capability-vector allocator on the 120
   routed-expert tensors (or finer tiles/expert groups if loader supports),
   build candidate, test on micro-gate, then full gate once.

---

# Paper read: 2606.00206 — "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not"

Date: 2026-12-26. Authors: Lotfi, Kirichenko, Li, Liu (FAIR/Meta).
Core finding: aggressive PTQ makes reasoning models overthink. In up to 52%
of failures, the quantized model reaches the correct intermediate answer but
fails to commit, branches into alternatives, and never emits the final answer.
AWQ 3-bit on Qwen-1.5B: MATH-500 85.6% -> 47.0% accuracy and 5.2K -> 23.4K
CoT tokens; overthinking errors 19 -> 139 (7.3x); accuracy loss correlates
with CoT inflation (Spearman rho = -0.73 across 28 model-quant pairs).
Token-level KL between quantized and BF16 output distributions is highest on
hesitation/branching tokens ("Wait", "But", "Alternatively", "maybe", "Hmm"…)
and correlates with next-token entropy (rho=.92); math/format tokens have
lowest KL.
Intervention: training-free fixed logit penalty -lambda on a hand-curated list
of 50 overthinking markers at each decode step. Sweep lambda 0.5-4.0:
Qwen-1.5B 3-bit AWQ MATH 47.0 -> 61.2% and 23.4K -> 12.9K tokens; average
accuracy +6.2 pts and CoT -28%. Across 5 models (1.5B-32B), 3 quant methods,
5 benchmarks: CoT -12-23% average, accuracy preserved/improved; overthinking
errors -58% in one setting. Random-token penalty neutral; low-KL-token penalty
catastrophic; high-KL-token list worse than curated semantic list because it
contains useful tokens. BF16 models also shorten 5.6-10% (quantization
amplifies an existing tendency, not a new failure mode).
GPTQ calibration in the paper: model-generated reasoning traces on NuminaMath
(128 seqs x 2048); AWQ uses Pile; FlatQuant uses WikiText2. GPTQ W3 retains
71.6% MATH vs AWQ W3 47.0% on Qwen-1.5B — calibration data is a huge lever.
Limitations: fixed lambda every step, manually curated English list, only
math/code/science benchmarks.

## Implications for Facet

1. **Runtime feature (zero VRAM, one knob)**: Loom's llama-server already
   supports `logit_bias`; test a Facet overthinking profile on quality/small
   with token-id biases for the 50 marker tokens (leading-space forms per
   Qwen4 tokenizer; verify single-tokenization). Make optional recommended
   decoding setting for thinking mode; test IFEval/tools/general side effects
   before making default; consider thinking-only bias in Loom (we own fork).
2. **Allocation objective**: include overthinking/high-entropy token KL and
   CoT-length/termination penalty as capability-loss profile in the proposed
   allocation pipeline. Overthinking markers are largely at high-entropy
   positions, so weight calibration KL by teacher entropy / marker margin.
   Model-specific marker list can be derived from quantized-vs-higher-bit
   token KL on self-generated traces, then semantically curated — better
   than hand list portability across tokenizers/languages.
3. **Calibration**: use model-generated reasoning traces (self/teacher) plus
   general/instruction/code data for imatrix/quantization calibration; avoid
   WikiText-only (also supports `2612.01177`, which found WikiText calibration
   inflates CoT 56-86% and loops/truncation).
4. **Evaluation**: record CoT length/truncation as first-class alongside
   accuracy; on same protocol, our quality vs quality-plus prompt outputs
   show solved-by-plus items often much shorter with fewer markers (e.g.
   hmmt2024:15 21.9K -> 14.1K tokens, markers 280 -> 105; gpqa17 32K cap ->
   1.9K; gpqa30 5.6K -> 1.0K; gpqa63 9.9K -> 4.3K). This is consistent with
   the paper's mechanism; test logit bias directly on quality's failure set.
5. **Unique Facet combination**: exact-budget capability/termination-aware
   quantization + multi-domain calibration + quantization-aware overthinking
   guardrail (and, if validated, a model-specific marker/KL derivation).
   None of RCO/GSQ/MACaQ includes this runtime behavior; RCO optimizes generic
   KL and GSQ the scalar grid.
