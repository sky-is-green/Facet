# Measurement quality, gaps, and the evaluation ladder

Facet's goal is the smallest checkpoint with the least capability loss, and the
recipe improves only against measurements. This file records what our current
gates actually resolve, what they miss, and what a better measurement stack
should look like. The short answer to "are HS and WG good measures of
quantization damage?" is:

> **They are useful, cheap, paired screens, not a sufficient measure of
> quantization damage.** They are multiple-choice likelihood tasks, near
> ceiling, English-only, and insensitive to generation failures, calibration,
> math/code execution, long context and vision. They can disagree with AIME
> and with PPL; at n=1000 their paired resolution is ~1-2 pt on HellaSwag and
> ~3-4 pt on WinoGrande in our arms, and most HellaSwag items never flip.

## 1. What we currently measure

| gate | what it actually measures | cost/refresh | main blind spots |
|---|---|---|---|
| PPL: WikiText-2 test 200x512, C4-val/GSM8K-train/code-eval 50x512 | next-token likelihood across web prose, web text, grade-school math and code | cheap; Strata teacher-forced log-probs for D3, Loom reference for small | four fixed slices; not a capability score; multilingual/math-dense PPL still open |
| HellaSwag 1000 / WinoGrande 1000 | 4-way and binary raw loglikelihood on commonsense/coreference | cheap, paired; Strata D3, Loom small | near ceiling; multiple-choice likelihood, not generation; WG high flip noise |
| AIME-30 32K `xhigh` | 25 AIME 2025 + 5 HMMT 2024, temp 1.0, top-p .95/top-k 20 | D3 ~27 min; small Loom reference | 30 items, one seed, high variance; answer-room policy differs by engine |
| MATH-500-100, GPQA-Diamond 198, reasoning100-64K | generative math/science/reasoning with extractor and thread-safe grader audit | 9-113 min D3; one seed | subsets; GPQA public MC mirror; one run and engine differences |
| IFEval-541 strict/loose | instruction-following, thinking off, 1024 cap + 4096 strict-fail reruns | 41 min D3; serialized | 1024-token answers; one seed; reruns only strict failures |
| tools100 / coding25 | state-tool and executable-code diagnostics | 12-50 min D3 | diagnostic only; frozen harnesses need repair; small subsets |
| Vision150 F16 | 50 each DocVQA/ChartQA/MMMU; D3 Strata zero caps, small Loom cap-extended | 38 min D3; 150 items | fixed 150; MMMU reasoning; single engine pairing |
| MTP / runtime / cache | speed, acceptance, VRAM, RAM, hit rates | minutes-hours | no quality signal by itself |

The 2026-12 campaign adds ARC-Challenge/Easy, GSM8K (400), IFEval, HumanEval,
and MBPP (200) for release small only. They are not yet run across the other
arms or candidates; see the gap register in §4. The 2026-12 selection screen
(16K/high AIME, 32K 100-item confirm, WikiText-2 train PPL) is retained in §2
and §6 as historical detail; the current strong-gate table is in
[`strong-gate.md`](strong-gate.md).

## 2. What HS/WG can and cannot resolve

### Empirical paired power from our logs

We reconstructed per-item correctness from the cumulative HS/WG logs (exact
McNemar; paired 95% CI from the discordant cells; approximate 80%-power MDE
from the observed discordant rate at n=1000). No new runs were needed.

HellaSwag 1000 (11 arms, each 1000 items):

- 745 items are correct in **every** arm; 135 are correct in **none**; only
  **120 items (12%) distinguish any two arms**.
- Across the 13 main arm pairs, discordant rates were **1.1-5.6%**, giving
  approximate 80%-power MDE **0.9-2.1 pt**.
- PLE precision pairs (same body, table swapped): Q4 vs BF16 HS **+0.3 pt**
  (7 Q4-only / 4 BF16-only, p=.55; 1.1% discordant); Q4 vs Q8 **-0.3 pt**
  (6/9, p=.61; 1.5%).
- Only ISTA IQ3_XXS gave a clear HS move: vs small **+3.0 pt** (10/40
  discordant, p=2.4e-5) and vs previous quality +1.6 pt (16/32, p=.029). Unsloth
  IQ2_XXS vs small was -0.4 pt (16/20, p=.62); ISTA IQ2_S vs small -0.8 pt
  (24/32, p=.35); M2 MACaQ275 vs release small +0.5 pt (22/17, p=.52).

WinoGrande 1000 (same 11 arms):

- 474 items are correct in every arm; 84 in none; **442 items (44%) vary**.
- Across the 13 main pairs, discordant rates were **7.7-17.8%**, giving
  approximate 80%-power MDE **2.5-3.7 pt**. WinoGrande is more sensitive but
  also much noisier.
- PLE pairs: Q4 vs BF16 **+0.7 pt** (43/36, p=.50; 7.9% discordant); Q4 vs Q8
  **+0.5 pt** (41/36, p=.65; 7.7%).
- Significant moves: ISTA IQ2_S vs small **-3.3 pt** for ISTA (100/67,
  p=.013). Quality vs ISTA IQ3_XXS +1.2 pt (77/65, p=.36); Unsloth IQ2_XXS vs
  small -1.8 pt (95/77, p=.19); M2 MACaQ275 vs small -1.6 pt (85/69, p=.23);
  external MACaQ-R vs small -2.0 pt (94/74, p=.14).

Read that together with the result that PPL, HS/WG and AIME rank arms
differently: over our six release/competitor arms with a full 20x512 PPL +
HS/WG + AIME-30 row, the rank correlation was weak (Spearman n=6, illustrative
only): PPL vs HS -0.14, PPL vs WG +0.26, PPL vs AIME -0.31, HS vs WG -0.26,
WG vs AIME +0.09, HS vs AIME +0.77. HS is not "the" quantization-damage metric
either; it was near-flat for the PLE table swaps while BF16 showed a
non-significant +5/90 AIME and +5/100 reasoning direction.

### Why they are structurally limited

1. **Likelihood, not generation.** Both score candidate continuations by
   loglikelihood, close to next-token modelling; they never exercise the model
   generating a long chain, stopping, formatting an answer, calling a tool, or
   being wrong in a loop.
2. **Saturation and headroom.** HellaSwag sits near 80-83% with a small
   discriminative subset; a 1 pt difference is a handful of items. WinoGrande
   sits near 71-75% and flips 8-18% of items between close arms.
3. **Domain mismatch.** Both are short English multiple-choice tasks. Math,
   code, multilingual, instruction-following, long-context and vision damage
   can be larger and is not visible here.
4. **Multiple-choice QA can mis-rank.** MACaQ's paper and evaluation explicitly
   prefer generative IFEval/MATH-500 alongside perplexity, noting both
   accumulation effects over generations and known limitations of
   multiple-choice QA.
5. **No failure-mode telemetry.** The Scion work showed that termination/EOS
   and repetition loops can be first-order quantization damage on this
   architecture class. HS/WG would not detect a model that loops in open-ended
   generation but still ranks four endings correctly.

### AIME-30 is a noisy screen with caps

From the stored 2026-12 AIME-30 files (first 30 reasoning items, 16K cap,
thinking high, temp 1.0, 3 slots; historical screen):

| arm | score /30 | caps | mean completion tok |
|---|---:|---:|---:|
| small Q4 run 1 / 2 / 3 | 18 / 15 / 14 | 10 / 11 / 14 | 8.0k / 9.1k / 10.2k |
| small BF16 run 1 / 2 / 3 | 20 / 16 / 16 | 9 / 12 / 11 | 8.3k / 9.6k / 9.1k |
| previous quality Q4 | 17 | 11 | 8.9k |
| Unsloth IQ2_XXS / IQ2_S | 15 / 17 | 12 / 12 | 9.5k / 9.5k |
| ISTA IQ2_S / IQ3_XXS | 16 / 18 | 13 / 8 | 9.0k / 7.2k |

The small-Q4 three-run SD is ~2.1 items (~7 pts); all competitor screens are
15-18/30, and 8-13 of 30 items hit the 16K cap. The 100-item confirm captured
a +5 pt BF16 direction (Q4 52/100 vs BF16 57/100) with 22/20 caps and p=.30.
**The 16K/30-item screen cannot resolve small reasoning differences, and even
the 32K/100-item confirm is underpowered for a 5 pt effect.** A capped item
counts as wrong, so a model that reasons longer is penalized; ISTA's card uses
reasoning effort `xhigh` with much longer generation budgets (and 10 runs for
AIME25). The current D3 strong gate instead uses 32K `xhigh` with cap
corrections (small Loom cap-extended 20/30; D3 Strata 23/30, 0 caps), still
one seed; see [`strong-gate.md`](strong-gate.md).

## 3. Recommended evaluation ladder

The recipe should use a layered measurement system, from cheap/direct
quantization-damage metrics to capability gates that reflect actual use. The
concrete benchmark shortlist, protocols, assets and stage budgets are scoped
in [`eval-scope.md`](eval-scope.md).

### Tier 0 - sanity and failure modes (fast)

- Load, short chat, arithmetic, EOS/termination on open-ended prompts, maximum
  generated length distribution, repetition-loop rate; structured output/JSON
  and one tool call. A model that loops or does not stop fails regardless of
  PPL.
- Exact format: one config/engine, fixed seeds where possible, deterministic
  greedy smoke; verify tokenizer/template.

### Tier 1 - teacher-relative likelihood and domain shift (partially measured)

- **KL divergence to the BF16/FP8 teacher** on held-out text (token-level KL
  measured against teacher logits; report mean, 95th percentile, per domain and
  per token position). MACaQ uses KL to FP16 as its headline quality metric and
  reports e.g. Qwen3.6 Q4_K_XL Unsloth 0.015731 vs MACaQ-R 0.013367 at the same
  size. This is the most direct quantization-damage number; D3 now has a
  local 32-window eval-disjoint slice measurement (KL 0.070220, top-1 90.81%;
  previous quality 0.106834; small 0.146756), while full-corpus and per-domain
  KL remain open.
- **How to measure it with the existing engine:** `llama-perplexity` already
  has the full llama.cpp KL machinery (`--save-all-logits` on the teacher,
  then `--kl-divergence-base` + `--kl-divergence` on each student). The logit
  file is large (~11 GiB for a LLaMA-2-8B / ~37 GiB for LLaMA-3-8B on full
  WikiText-2 test), so start with a fixed held-out slice and report the exact
  slice size. It prints KLD, mean Δp of the correct token, RMS Δp, "same top
  p" (top-1 agreement), PPL ratio/difference and per-token distribution
  statistics.

  ```bash
  # once, on the held-out slice (teacher = FP16/BF16 GGUF)
  llama-perplexity -m <teacher-f16.gguf> -f <heldout.txt> \
    -c 512 -b 512 -ub 512 --chunks <N> \
    --save-all-logits <heldout.kld>

  # each student
  llama-perplexity -m <student.gguf> --ple <table> -f <heldout.txt> \
    -c 512 -b 512 -ub 512 --chunks <N> \
    --kl-divergence-base <heldout.kld> --kl-divergence
  ```
- **Top-1 agreement / RMS logit error / NLL ratio** against the teacher on
  the same tokens; cheap to compute alongside KL once logits are dumped.
- **Stratified held-out PPL** (not just WikiText-2): the D3 strong gate now
  covers WikiText-2 test, C4-val, GSM8K-train and code-eval. Multilingual,
  math-dense, chat/tool traces and NLL ratio to teacher remain open; MACaQ
  reports WikiText-2 and C4. Report NLL ratio to teacher or FP16 baseline,
  not only absolute PPL.
- **Calibration/test separation:** hold out calibration text from every eval.
  D3 uses an eval-disjoint teacher imatrix over 131,072 mixed-corpus tokens;
  the legacy small/2026-12 imatrix still uses WikiText-2 train (and PPL train
  split). Keep calibration disjoint for every arm; MACaQ's docs explicitly
  warn to keep evaluation text separate from calibration.

### Tier 2 - generation capability battery (standardize across all arms)

- **Reasoning:** AIME25/HMMT/MATH-500 with enough runs (3-10 seeds at temp 1.0
  and reported mean ± SE), `xhigh` effort where supported, and **no low 16K/32K
  cap** (or report capped and uncapped separately with caps as stop-condition,
  not wrong by default). Track caps/termination separately from correctness.
- **Instruction following:** IFEval strict prompt-level (as in MACaQ's 10-seed
  table) and a small schema/tool-use checkset.
- **Code:** LiveCodeBench v6, HumanEval, MBPP; add an agentic harness
  (Terminal-Bench/DeepSWE style) only when the cheaper tiers pass.
- **Knowledge/reasoning:** GPQA-Diamond (3 samples) if aiming to compare to
  ISTA's numbers; otherwise do not cross-compare our AIME-30 to their AIME25.
- **Run the same battery across all arms** with matched active experts,
  effort, completion budget, table precision and engine. Report paired item
  deltas and exact CIs; repeat generation seeds.

### Tier 3 - long context and vision

- RULER / LongBench v2 and long summarization/aggregation; NIAH is saturated
  and only proves retrieval at 1M.
- Full Vision150 per promoted candidate (and an F16 control on the same engine
  config); raise MMMU cap or report capped fraction.

### Tier 4 - packaging and delivery

- Package bytes and component bytes (body, table, projector, MTP), runtime
  VRAM/RAM, cache hit/decode/prefill TTFT, standard-runtime compatibility
  (stock `llama.cpp` vs Loom/Strata custom PLE type), and cost per capability
  point.

## 4. Gap register

Status as of 2026-12-29. P0 = needed before the next promotion/claim; P1 =
needed for a credible external comparison; P2 = later research.

| gap | why it matters | current state | next step | priority |
|---|---|---|---|---|
| KL / top-1 vs teacher | direct quantization damage; MACaQ's headline metric | **local 32-window slice measured** (D3 0.070220/top-1 90.81%, previous quality 0.106834, small 0.146756; 8,160 scored positions); full-corpus KL open | expand teacher logits to more held-out windows/domains and report mean/p95 KL + top-1 | **P1** |
| OOD/domain PPL | WikiText-2-only hides code/math/multilingual shift; calibration overlap | strong gate now measures WikiText-2 test, C4-val, GSM8K-train and code-eval for D3/small; multilingual/math dense still open | add multilingual/math PPL and keep calibration held out | **P1** |
| Calibration hygiene | imatrix uses WikiText-2 train also used for PPL; MACaQ warns to separate | D3 uses teacher-activation imatrix over 131,072 tokens from the 160,073-token eval-disjoint mixed corpus (`imatrix-teacher.gguf`); small still uses legacy WikiText-2 train imatrix | keep D3 calibration separate; consider teacher/mixed imatrix for small | **P1** |
| AIME cap/effort mismatch | 16K/32K caps count as wrong; ISTA uses xhigh and much longer budgets | strong gate uses 32K `xhigh` with cap corrections (small Loom cap-extended 20/30; D3 Strata 23/30, 0 caps); single seed | run repeated seeds; compare on same protocol | **P1** |
| Matched top-k and table | Facet top-12 vs competitors top-8; ISTA shipped card uses BF16 table | Unsloth top-12 PPL exists (IQ2_XXS 8.1126 vs 8.2308; IQ2_S 7.9165 vs 8.1218 at 20x512) but no HS/WG/AIME; ISTA only with Facet Q4 table | run top-12 HS/WG/AIME for Unsloth/ISTA; add BF16-table ISTA controls; state confounds in every table | **P1** |
| Common capability battery across arms | competitors use partial gates; full Tier 2/3 battery not run across arms; no LCB/agentic | D3 quality now has the full strong gate on Strata (PPL, HS/WG, AIME, MATH, GPQA, reasoning100, IFEval, Vision150, tools, coding); competitors still partial (HS/WG/AIME) | run the Tier 2 battery on competitors/candidates; report recovery vs BF16 base | **P1** |
| Generation failure modes | loops/EOS/formatting are quantization-damage modes invisible to HS/WG/PPL | Scion experiments showed EOS/loop failures; D3 strong gate records caps/finish_reason (0 length caps on Strata) but has no systematic repetition monitor | add termination/length/repetition metrics + IFEval/JSON/tool-call smoke to every gate | **P1** |
| Reasoning confirm coding/tools thirds | 300-item confirm not complete | D3 strong gate has reasoning100, coding25 diagnostic and tools100 diagnostic; full 300-item/32K confirm and fixed coding/tools protocols open | run fixed 100 coding + 100 tools and complete the confirm | **P1** |
| Vision full-set control | F16 full-set baseline and matched control needed before promoting the Q8 projector | D3 quality F16 137/150 (Strata, 0 caps); small Loom cap-extended 143/150; Q8 candidate only 30-item slice 28/30 | run Q8 full-set and matched F16/Vision controls if Q8 is promoted | **P1** |
| Long context quality | NIAH saturated; no aggregation/multi-hop | NIAH 1M; no RULER/LongBench/summarization | add RULER/LongBench v2/long summary subset | **P2** |
| Per-tensor search scope | ISTA RCO searches 161 tensor choices incl attention/output; our maps fix dense/attention/emb/head | expert allocation and body precision swept; initial maps hand-built | try dense/attention per-tensor search and a GSQ/RCO-style search over our codecs; test BF16 token embedding | **P1 research** |
| Standard-runtime compatibility | Facet Q4_G128 table needs Loom or Strata; stock llama.cpp lacks type 147; ISTA/MACaQ use standard llama.cpp (ISTA optional Strata) | custom type 147 + `--ple` in Loom/Strata; standard alternatives Q8_0 21.76 GB or BF16 40.96 GB tested only for our body | document the portability/size tradeoff; consider standard table option or kernel upstreaming | **P2** |
| Multiple seeds/repeats | temp-1.0 generations vary; single-run AIME-30 can differ by 4+ items | 3 PLE repeats; D3/quality strong gate one run; one run per competitor/confirm | repeat at least 3 seeds/runs for any promoted candidate; report CI | **P1** |

## 5. What "good" would look like for the next candidate

A candidate promotion should carry, at minimum:

1. Tier 0 pass (termination, formatting, smoke).
2. Tier 1 teacher KL/top-1 + OOD/domain PPL on held-out calibration/eval splits.
3. Tier 2: uncapped xhigh reasoning screen with repeats, IFEval strict,
   HumanEval/MBPP or LiveCodeBench, and HS/WG only as a cheap auxiliary.
4. Tier 3 full Vision150 with an F16 matched control; RULER/LongBench once
   long context is part of the claim.
5. Matched active-expert/table/engine comparison notes and raw JSONL for every
   cell.

This is deliberately more expensive than the current gate. The current gate
was sufficient to reject large losses and catch regressions, but it is not
sufficient to claim a candidate is a capability-preserving replacement at tiny
size.

## 6. Update after 2026-12-24..26 gate and audit (previous-quality archive)

- The stronger gate added four-domain PPL, AIME/MATH/GPQA/reasoning at extended
  caps, IFEval-541, tools100, coding25 and Vision150 for the two released
  points; results and exact paired statistics are in
  [`strong-gate-previous-quality.md`](strong-gate-previous-quality.md).
- **Harness defects found and corrected for analysis:** `math_verify 0.9.0`
  parse fails in worker threads (sequentially regraded); extractor missed
  prose-only answers; coding runner only executed Python; tools strict grading
  treated recoverable invalid-op attempts and a manifest self-listing
  ambiguity as failures; fixed 1024 caps penalized long answers. Frozen assets
  were not modified. Detail: [`QUALITY-FAILURE-AUDIT.md`](../results/strong-gate/quality-audit/QUALITY-FAILURE-AUDIT.md).
- **Caps:** all small and previous-quality caps were extended/rerun; cap solutions and
  remaining caps are reported separately. Residual differences are mostly
  reasoning slips, hard GPQA/instruction-following errors and non-termination.
- **Generation-failure proxy test:** overthinking markers, length/cap and
  next-token entropy were near chance for predicting quality-plus failure
  flips (within-domain AUC ~0.50-0.56); mixed-calibration activation-energy
  routing was modest (AUC .61) but collapsed at tensor-group level. See
  [`overthinking.md`](overthinking.md) and
  [`calibration-allocation.md`](calibration-allocation.md).
- **Calibration hygiene:** a disjoint mixed-domain self-trace/WikiText-train/code
  imatrix was tested with the same previous-quality recipe. PPL was marginally
  lower on all four domains; AIME effective +3/30 (pair p=.25), IFEval tied;
  combining with marker bias did not stack. No recipe change was promoted.

## 7. D3 quality update (2026-12-29)

- **D3 replaces previous quality** (`docs/strong-gate.md`,
  `results/strong-gate-d3/`). D3 quality was evaluated on Strata `q4_facet`
  through the full strong gate: AIME-30 23/30 (0 caps), MATH-500 98/100
  audited, GPQA-Diamond 176/198 (0 caps), reasoning100 86/100, IFEval
  82.81%/86.32% cap-extended (448/467), Vision150 137/150 (Strata CPU
  reader, 0 caps), HS/WG 82.2%/73.8%, tools 73/100 state-correct, coding 8/25
  language-aware diagnostic, PPL 7.3003/12.4539/1.5865/1.6072. Small is the
  frozen Loom cap-extended reference; full paired statistics and protocol
  caveats are in `strong-gate.md`.
- **Teacher-relative KL/top-1** is now measured on the local 32-window
  eval-disjoint slice: D3 0.070220 / 90.81% top-1 (8,160 scored positions),
  previous quality 0.106834, small 0.146756. This resolves the earlier
  "not measured" blocker for the local slice; full-corpus/large-slice KL and
  held-out domain breakdowns remain open.
- **Calibration/teacher sweep:** D3 uses the F16/FP8 teacher body exported
  from the FP8 base, a layer-wise streaming teacher pass (float32 RoPE),
  131,072 calibration tokens from the eval-disjoint mixed corpus, and a
  712-entry teacher imatrix. The exact-budget DP allocation selected late
  gate/up IQ3_S (layers 20-39), shared Q6_K, down IQ3_XXS and Q4_K MTP; D3
  beat equal-byte D4/E on teacher KL.
- **Not measured / open:** full-corpus teacher KL, repeated AIME/GPQA seeds,
  D3's 12 GB cache profile, full MATH-500, full coding/tools protocols,
  RULER/LongBench and long-form 1M generation on Strata.
