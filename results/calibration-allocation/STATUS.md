# Calibration/allocation line: mixed-domain imatrix experiment

> **Historical (2026-12-29):** these experiments and numbers use the
> **previous quality** body (`quality-IQ2_S-IQ3_XXS.gguf`), superseded by D3
> on 2026-12-29. Current quality evidence is in
> [`../strong-gate-d3/`](../strong-gate-d3/) and
> [`../../docs/strong-gate.md`](../../docs/strong-gate.md); this line is
> summarized in [`../../docs/calibration-allocation.md`](../../docs/calibration-allocation.md).

## Goal
Test whether a capability-profiled, self-trace + multi-domain calibration bank improves
the released quality recipe without changing bits/types, before building a principled
allocator. Evaluation assets and release models stay untouched.

## Corpus (eval-disjoint)
- `calibration/prompts.jsonl` (76 synthetic prompts) + `calibration/prompts2.jsonl`
  (50 harder reasoning/coding prompts); generated non-eval prompts only.
- Model-native traces generated from `quality-plus` (thinking on):
  `self_traces.jsonl` (76, 52,766 tokens) and `self_traces2.jsonl` (50, 95,688 tokens;
  35 hit the 2048-token trace cap). 126 prompts total, 0 errors.
- `corpus-mixed.txt`: 159,858 tokens = self-traces 95,978 (math 49K, code 33K,
  instruction 14K, logic 4K) + WikiText-2 **train** 38,377 + local Python stdlib code
  25,503. No evaluation items; WikiText-2 test, C4 val, GSM8K eval, code-eval, IFEval,
  AIME, GPQA, MATH500, Vision150 are all disjoint.
- Details: `calibration/corpus-manifest.json`.

## Imatrix
- Initial attempt on `sweep/inputs/f16-body.gguf` (66 GB) on GPU1 hit the auto-fit
  partial-offload/slab fallback, filled 20.4 GB VRAM and stalled; killed and confirmed
  GPU1 back to idle.
- Fixed run: `llama-imatrix` on the 15.0 GB release-quality body + lazy PLE table
  (`--ple table --lazy-mode auto -ngl 99 -fa on -c 512 -b 512 --chunks 256`).
  Completed rc=0 in 6.5 min; peak GPU1 VRAM 13,461 MiB (watchdog armed at 20,100 MiB).
- Artifact: `calibration/imatrix-mixed.gguf` (377 MiB, 3048 entries).
- Note: activation statistics come from the released quantized quality weights, not the
  66 GB F16 checkpoint (F16 does not fit the local 20 GB card); this is an approximation
  vs the original F16-computed imatrix.

## Requantized body
- `calibration/quality-calibmix.gguf`: exact previous-quality recipe (`baseline-quality.txt`,
  identical to the pre-D3 `facet-repo/recipes/iq-tensor-types.txt`) requantized from `f16-body`
  using `imatrix-mixed.gguf`; merged with release tensors for compatibility.
- Verification (`calibration/model-manifest.json`): same 1053 tensor names/order/types/
  shapes as release quality, same byte size 15,000,906,080 bytes, sha256
  `f2f311afbb92649cfc7e9b1c7c011b17bb89088cc19e0491cc2c8d8ca9973b88`.
  - 743 tensors byte-identical to release.
  - 310 tensors changed: 120 routed expert tensors (80 IQ2_S gate/up, 40 IQ3_XXS down),
    190 Q6_K attention/SSM/misc tensors.
  - 274 release tensors kept: 242 hc Q6_K (local quantizer emitted Q8_0; keeping release
    Q6_K avoids changing the released type) and 32 `blk.40.*` MTP tensors; 6 PLE small
    tensors also kept from release.

## Phase A evaluation (in progress)
`calibration/run_calibmix_phaseA.sh` on GPU1, sequential:
1. Four-domain PPL (WikiText-2 test 200 chunks; C4-val, GSM8K-train, code-eval 50 chunks).
2. Full AIME-30, 32K, temp 1.0/top-p .95/top-k 20, effort xhigh, thinking on,
   `-cmoe` with `MOE_EXPERT_CACHE_MIB=6144`.
3. Full IFEval-541, thinking off, 1024 tokens, same grader/protocol as frozen gate.

Compare against released quality baseline: PPL 7.4728 / 12.7687 / 1.6153 / 1.6229;
AIME stored 21/30 (6 caps), effective after cap continuation 23/30; IFEval 446/541
strict, 465/541 loose.

## Correction (2026-12-26 15:47 UTC): AIME server flags
The first AIME pass mistakenly added `-cmoe` + `MOE_EXPERT_CACHE_MIB=6144`
(the larger quality-plus workaround) even though the released-quality baseline
(`strong-gate/run_pass1.sh`) ran AIME without either flag. On the 20 GB card that
forced a 12,016 MiB pinned host-expert mirror in system RAM (server RssAnon
~16 GB) on top of lazy PLE table page-cache reads, pushing the 30 GB machine toward
its RAM ceiling/zram swap. Stopped at 14/30 completed items (saved to
`calibration/results/aime30-full-32k-xhigh.cmoe-partial14.jsonl`; not used for
scoring). Restarted phase A from scratch with the exact baseline AIME server flags:
`-c 98304 -np 3 -ngl 99 -fa on -fit off --jinja` (no `-cmoe`, no cache env).
After stopping, system RAM returned to ~5 GiB used / ~25 GiB available and GPU1 to
26 MiB used.

## Phase A results (cap-corrected, 2026-12-26)
- AIME-30: raw 21/30 correct, 8 caps, 1 wrong; +32K exact-prefix continuation
  solved 5/8 caps -> effective **26/30** (3 caps, 1 wrong). Released quality
  baseline effective **23/30** (2/6 caps solved, 4 caps, 3 wrong). Item-level:
  3 calibmix-only wins, 0 losses, exact two-sided p=0.25.
- IFEval-541: raw 1024 strict 432 / loose 446 (43 caps). Fresh 4096 reruns of
  all 43 caps solved 35 strict / 36 loose -> effective **448 strict / 463 loose**
  (82.81% / 85.58%). Baseline effective 446 / 465 (82.44% / 85.95%), cap-corrected
  paired p=0.90 strict / 0.90 loose (tied).
- PPL: slightly lower on all four domains, within SE: 7.4644 vs 7.4728,
  12.7231 vs 12.7687, 1.6129 vs 1.6153, 1.6214 vs 1.6229.
- Full-model-on-GPU runs (no -cmoe) left system memory healthy (~25 GiB available
  after caps; GPU1 idle). Comparison summary: `calibration/results/phaseA-comparison.json`.

## Quick combined test: quality-calibmix + lambda=2 marker bias on prior failures
Ran 44 prior quality-plus-failure items (AIME 7 + GPQA 37), same 32K xhigh
protocol as overthinking validation2, full model on GPU1 no -cmoe.
- AIME7: control 1/7 (5 caps), lam2 2/7 (4 caps), combined 2/7 (4 caps).
  Combined vs lam2 1 win/1 loss (p=1.0); vs control 1/0.
- GPQA37: control 6/37 (17 caps), lam2 9/37 (17 caps), combined 8/37 (16 caps).
  Combined vs lam2 3 wins/4 losses (p=1.0); vs control 4/2 (p=.688).
- Pooled 44: control 7, lam2 11, combined 10; combined vs lam2 4W/5L (p=1.0).
No stacking signal; combined is slightly below lam2 alone on GPQA. See
`calibration/results/combined-fail-bias-summary.json`. System/GPU idle afterward
(~25 GiB available, GPU1 26 MiB).

## Proxy bake-off (2026-12-26)
Built 175 completed quality-plus failure labels (54 flips) and a text-only probe
on 167 items (53 flips; Vision excluded). Implemented a C++ forward probe over
the quality GGUF (`calibration/proxy/probe.cpp`) capturing:
- final-prompt-token next-token entropy/margin,
- per-layer MoE router entropy/max/top-12 mass (mean and final token),
- calibration activation-energy weighted routing (mixed vs WikiText imatrix),
- layerwise final-token hidden states for LLMGD-style forward geometry.
Also evaluated behavioral termination/overthinking-marker features.
Result: only mixed-calibration activation-energy weighted routing shows a modest
domain-controlled signal (pooled AUC .753, within-domain standardized AUC .612,
CI .523-.700; energy_wiki .519); router/geometry pooled AUCs ~.70 collapse to
~.51-.56 within domain; termination markers/output entropy near chance. See
`calibration/proxy/PROXY-BAKEOFF.md` and `bakeoff_domain_adjusted.json`.

## Short group-energy test (closes allocator-on-activation-energy)
Added domain imatrices (reasoning vs code+instruction). Across wiki, mixed,
reasoning, codeinst the 120-tensor group ranking is essentially identical
(Spearman .996-.999; top12 10-12/12; mixed vs wiki top12 12/12). Gate==up
exactly; total energy ~ routing count (median rho .996); per-expert ranking
unstable across domains (reasoning vs codeinst top200 15/200); group energy is
anti-aligned with quality role bits (rho -0.762 total, -0.478 rms). Do not build
allocator on activation energy alone; see `calibration/proxy/GROUP-ENERGY-SHORT-TEST.md`.
