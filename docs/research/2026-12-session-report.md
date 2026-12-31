# Facet capability-first quantization research — session report

Date: 2026-12-28; updated 2026-12-31. Working root:
`/home/penis/Desktop/work/facet-capability/`.

D3 quality was promoted and published on 2026-12-29 (GitHub commit
`2aaf1e3`; HF commits `c5056f1` and `0989865`). Small refresh candidates
tail-20 and D1 were tested through the full Strata gate on 2026-12-29..31 and
not promoted; current small remains unchanged. Frozen evaluation assets were
not modified. All GPU work ran on GPU1 (`HIP_VISIBLE_DEVICES=1`).

## 1. Teacher body, calibration pass, and teacher-relative KL

### Base + teacher body
- Staged the FP8 base (`Qwen/Qwen4-35B-A3B-FP8`, shards 11-33 = 41 GB) at
  `work/models-qwen4/qwen4-35b-fp8` (shards under `shards/`, compat tokenizer
  staged).
- Exported the 40-layer F16 body from the FP8 checkpoint with
  `qwen4exp_export.py --experts f16 --body f16 --ple none --use-temp-file`:
  `work/models-qwen4/qwen4-35b-f16-body.gguf` (66 GiB, 1021 tensors; export
  174 s, peak RSS 14.9 GB). This is the source for all requantization.
- Built a layer-wise streaming teacher pass (`scripts/teacher_stream.py`) that
  loads one layer at a time from FP8 shards into BF16 on GPU1, uses grouped-MoE
  (`_experts_implementation=grouped_mm`) + top-12 routing, gathers PLE rows on
  demand from the released Q4_G128 PLE table, and streams hidden states of
  width 8192. Validated bitwise against a 4-layer HF FP8 prefix (including PLE
  layer 1 and full-attention layer 3) after restoring standard float32 RoPE
  inverse frequencies (the old FP8 loader's `.to(bf16)` had rounded the
  non-persistent RoPE buffer; the streaming pass uses float32 inv_freq,
  matching standard runtime semantics).
- Calibration corpus: the existing eval-disjoint 160,073-token mixed corpus
  (`facet-repo/results/calibration-allocation/corpus-mixed.txt`); split into
  256 calibration windows (131,072 tokens) + 56 held-out windows (28,672
  tokens) by seeded random window permutation (`data/calib_windows.npz`).
- Full teacher pass: 40 layers, 264 windows (256 calib + 8 extra), 263.9 s
  total. Saved per-layer stats (`calib/stats/layer_XX.pt`), layer-boundary
  activations for all 256 calibration windows (`calib/boundaries/`, 83 GB,
  41 x 256 x 512 x 8192 bf16; enables offline Hessian/refinement), and final
  hidden states.
- Router coverage (131,072 tokens, top-12): 712 tensor imatrix entries; every
  layer has 251-256/256 active experts (11 dead expert-layer slots total over
  10,240 slots). Dense/routed input second moments captured for all 712
  entries; built `data/imatrix-teacher.gguf` (189 MB, 256 chunks x 512).

### Teacher-relative KL pre-gate
- Built a 32-window eval slice (16 held-out mixed + 4 WikiText-2 test + 4
  C4-val + 4 code-eval + 4 GSM8K-train windows = 16,384 tokens; **8,160 scored
  second-half tokens**) and dumped exact teacher log-probs in Loom/llama.cpp
  `_logits_` format (`data/teacher-eval-32x512.kld`, 4.05 GB; teacher PPL on
  the slice 3.5034). Student evaluation uses Loom `llama-perplexity
  --kl-divergence-base` with the released Q4_G128 table, top-12 metadata,
  GPU1, `-ngl 99 -fa on -c 512 -b 512` (16 s per candidate).
- Also built an 8-window slice (`data/teacher-eval-8x512.kld`, 2040 scored
  positions) used for early smoke checks.
- Paired chunk-level SE is ~0.001-0.004 KLD; the 32-window slab has a large
  dynamic range (mean KL ~0.07-0.15) and consistently separates quantization
  recipes.

## 2. Baseline results (all KL vs FP16/FP8 teacher, 32-window slice)

| model | core bytes | body incl MTP | KLD ± SE | top-1 | PPL ratio | median KLD |
|---|---:|---:|---:|---:|---:|---:|
| release small | 11.93 GB (w/ MTP Q8) | 12,853,803,360 B | 0.146756 ± .004681 | 87.01% | 1.0878 | 0.02728 |
| release quality | 13.27 GB (w/ MTP F16) | 15,000,906,080 B | 0.106834 ± .003338 | 88.97% | 1.0666 | 0.02146 |
| quality teacher-imatrix baseline (top-12) | 13,366,498,592 B | 13,852,240,224 B est (+pure Q4 MTP) | **0.098902 ± .003063** | 89.41% | 1.0492 | 0.01970 |
| small teacher-imatrix baseline (top-12) | 12,024,321,312 B | 12,510,062,944 B est (+pure Q4 MTP) | 0.139446 ± .004217 | 87.13% | 1.0820 | 0.02911 |

- The quality teacher-imatrix baseline improves every domain over released
  quality (paired chunk ΔKLD -0.01205 ± 0.00109, t=-11.1; top-1 +0.44 pt):
  holdout -0.0144, C4 -0.0120, code -0.0103, GSM -0.0086, Wiki -0.0079.
  It has +82 MB from the current Loom quantizer's `hc_*` Q8_0 floor (released
  quality has HC Q6_K) plus teacher-imatrix requantization; both are part of
  the new baseline recipe under the current quantizer.
- The baseline itself changes capability behavior substantially: on the 95
  held-out quality IFEval strict failures at the frozen 4096-cap protocol, the
  released quality body scores 0/95 by construction (quality-plus historical
  result: 44/95 strict solved), while the teacher-imatrix baseline solves
  **35/95 strict** (46 loose) with no extra expert bits. This is a conditional
  failure-set rescue rate, not a full-benchmark claim.

## 3. Per-tensor / per-layer sensitivity sweep (ΔKLD vs quality baseline)

All deltas are teacher KLD relative to `quality-teacherim`; bytes are core-body
bytes; paired chunk SE is given where useful (full table:
`results/paired-summary.txt`). Donor tensors were quantized with the same
teacher imatrix and swapped byte-exactly into the baseline body.

| change | Δ bytes | ΔKLD (paired ± se) | top-1 Δ | PPL ratio |
|---|---:|---:|---:|---:|
| gate/up IQ3_XXS, all 40 layers | +1.342 GB | **-0.02817 ± .00443** | +1.51 pt | 1.0248 |
| gate/up IQ3_XXS, layers 20-39 | +0.671 GB | **-0.01929 ± .00347** | +0.60 | 1.0351 |
| gate/up IQ3_XXS, layers 0-19 | +0.671 GB | -0.00918 ± .00236 | +0.66 | 1.0372 |
| gate/up IQ3_XXS, layers 20-29 | +0.336 GB | -0.01017 ± .00250 | +0.38 | — |
| gate/up IQ3_XXS, layers 30-39 | +0.336 GB | -0.00816 ± .00179 | +0.15 | — |
| gate/up IQ3_XXS, layers 0-9 | +0.336 GB | -0.00395 ± .00170 | +0.06 | — |
| gate/up IQ3_XXS, layers 10-19 | +0.336 GB | -0.00381 ± .00220 | +0.32 | — |
| gate-only IQ3_XXS, all layers | +0.671 GB | -0.01398 ± .00299 | +0.48 | 1.0347 |
| up-only IQ3_XXS, all layers | +0.671 GB | -0.01482 ± .00292 | +0.58 | 1.0333 |
| gate/up IQ3_S, layers 20-39 (from IQ2_S) | +1.174 GB | **-0.02898 ± .00454** | +1.54 | 1.0292 |
| gate/up IQ3_S, layers 20-29 | +0.587 GB | -0.01516 ± .00263 | +0.93 | 1.0397 |
| gate/up IQ3_S, layers 30-39 | +0.587 GB | -0.01220 ± .00286 | +0.26 | 1.0377 |
| down IQ3_S, all layers | +0.503 GB | -0.00653 ± .00203 | -0.11 | 1.0430 |
| down IQ3_S, layers 0-19 | +0.252 GB | -0.00510 ± .00220 | -0.12 | 1.0403 |
| down IQ3_S, layers 20-39 | +0.252 GB | -0.00382 ± .00159 | +0.17 | 1.0497 |
| down IQ4_XS, all layers | +1.594 GB | -0.01800 ± .00286 | +0.85 | 1.0383 |
| down IQ4_XS, layers 0-19 | +0.797 GB | -0.00920 ± .00224 | +0.31 | 1.0400 |
| down IQ4_XS, layers 20-39 | +0.797 GB | -0.00981 ± .00152 | +0.26 | 1.0449 |
| dense/attn/SSM Q6_K→Q8_0, all | +0.311 GB | -0.00034 ± .00157 | 0 | 1.0526 |
| dense/attn/SSM Q6_K→Q8_0, early/late 20 | +0.155 GB | -0.00093 / +0.00093 | -0.10 / +0.01 | — |
| dense/attn/SSM Q6_K→Q5_K, all | -0.170 GB | **+0.00612 ± .00186** | -0.38 | 1.0560 |
| emb+head Q5_K→Q6_K | +0.135 GB | -0.00014 ± .00126 | +0.16 | 1.0494 |
| shared expert Q8_0→Q6_K | -0.030 GB | +0.00027 ± .00152 | -0.04 | 1.0509 |
| HC Q8_0→Q6_K | -0.083 GB | +0.00086 ± .00148 | -0.07 | 1.0491 |

**Read:**
- Routed-expert **gate/up bits dominate**; the cliff is at layer 20: late
  layers 20-39 are ~2.5x more sensitive per byte than early layers.
- Upgrading **tail gate/up further from IQ3_XXS to IQ3_S** is also efficient
  (~0.019 KLD/GB incremental), better than spending the same bytes on down
  upgrades or early gate/up.
- Down upgrades are real but ~2x less efficient per byte; down layers are
  roughly uniform (early/late ambiguous at this noise). Dense/attention Q6_K
  is already near-saturated; Q8_0 is neutral, Q5_K costs KLD; emb/head and
  shared Q6 are neutral; HC Q6 frees 83 MB at small KLD cost but disables the
  fused HC mixer path (runtime penalty), so it was not adopted.
- Code-eval domain responds much less to expert upgrades (ΔKLD ~-0.006 vs
  -0.02..-0.04 elsewhere); the mixed/held-out, C4, GSM and Wiki domains move
  together.

## 4. Exact-budget allocation search and selected candidates

- `scripts/alloc_search.py` implements a multiple-choice DP over the measured
  tensor/quartile options under the **exact body budget**: release quality
  body bytes (15,000,906,080) − quality baseline core bytes
  (13,366,498,592) − pure Q4_K MTP tensor bytes (485,739,520) =
  **1,148,667,968 swap bytes** (shared-expert Q6 saving included as a
  negative-cost option; HC Q8 fixed to keep fused runtime). It selects:
  down layers 0-19 IQ3_S; gate/up layers 20-29 IQ3_S; gate/up layers 30-39
  IQ3_XXS; shared Q6_K (candidate **E**), with predicted ΔKLD -0.02816.
- Candidate variants built and evaluated:
  - **D3 (selected finalist)**: gate/up layers 20-39 → **IQ3_S**, shared
    experts Q8_0→Q6_K, everything else baseline. Core 14,510,429,472 B; full
    body with pure-Q4_K MTP 14,996,171,104 B (≤ release-quality body by
    4.73 MB). KLD **0.070220** (Δ -0.02868 vs baseline, -0.03661 / -34.3%
    vs released quality), top-1 90.81%, PPL ratio 1.0311, median KLD 0.01472.
  - **D4**: tail20 gate/up IQ3_XXS + all 40 down IQ3_XXS→IQ3_S + shared Q6;
    same exact bytes as D3; KLD 0.070699; top-1 90.33%.
  - **E**: optimizer's mixed allocation (same bytes as D3); KLD 0.071125;
    top-1 90.44%.
  - **D1**: tail20 gate/up IQ3_XXS + 34 down layers IQ3_S + shared Q6; core
    14,434,931,968 B; KLD 0.072254.
- D3 has the best KL/top-1 among the equal-byte variants and was chosen for
  capability validation; on full raw IFEval-541 it ties release quality while
  the other variants were not full-IFEval tested. Full body verified: 1053 tensors, `block_count=41`,
  per-layer `expert_used_count` array of 41 x 12, `compress_ratios` length 41,
  `nextn_predict_layers=1`, MTP pure-Q4_K 19 tensors + 9 F32 + 4 F16
  (`mtp-head-q4k-pure.gguf` 496,689,760 B).
- Package size accounting (F16 mmproj + released Q4_G128 table):
  D3 = 14,996,171,104 + 10,560,237,440 + 899,283,072 =
  **26,455,691,616 B**, 4,734,976 B smaller than released quality
  (26,460,426,592 B), with same table/mmproj.

### Capability checks on D3
- **Frozen-protocol PPL suite (strong-gate protocol, 512 context, GPU1):**

| domain | D3 | release quality | release small |
|---|---:|---:|---:|
| WikiText-2 test 200x512 | **7.3009 ± .0854** | 7.4728 ± .088 | 7.6044 ± .090 |
| C4-val 50x512 | **12.4273 ± .3207** | 12.7687 ± .332 | 13.0761 ± .340 |
| GSM8K-train 50x512 | **1.5801 ± .0207** | 1.6153 ± .022 | 1.7187 ± .026 |
| code-eval 50x512 | **1.6078 ± .0189** | 1.6229 ± .019 | 1.6309 ± .020 |

  All four domains are better than released quality at slightly smaller body
  size (PPL is only a smoke metric; capability gate below).
- **IFEval quality-failure recall (95 released-quality strict failures, same
  quality-plus-fail protocol: 4096 cap, temp 0, thinking off, concurrency 2,
  Loom server — conditional subset only, see full-541 caveat above):**
  - teacher-imatrix baseline: **35/95 strict** (46 loose)
  - D3: **43/95 strict** (52 loose); paired vs baseline 16 wins / 8 losses,
    exact two-sided p=0.152; historical quality-plus (gate/up IQ3_XXS all
    layers, 16.343 GB body) = 44/95 strict, overlap with D3 35, D3-only 8,
    quality-plus-only 9.
  - E: 37/95 strict (48 loose) — worse than D3 on the capability set despite
    near-tied teacher KL, supporting D3 as finalist.
- **Full IFEval-541 (frozen 1024-cap raw protocol, D3 full body):**
  D3 **433/541 strict (80.04%)**, loose 447/541 (82.62%), inst-strict 85.73%.
  Against stored release quality raw (435/541 strict, loose 454/541; small raw
  428/541, loose 444/541), D3 is statistically tied: vs quality strict 41
  D3-only wins / 43 quality-only wins (exact McNemar p=0.913), loose 34/41
  (p=0.489); vs small strict 40/35 wins/losses (ns). Cap-extension (4096)
  was not rerun for D3. Combined with the failure-only recall result, this
  shows conditional failure-set rescue does not imply a full-benchmark gain:
  D3 preserves full-IFEval capability (tie) at slightly smaller body and much
  better KL/PPL, while hard-failure recall looks improved (churn is large).

## 5. Small-budget line (preliminary, same teacher/calibration pipeline)

- Built `small-teacherim` from F16 body with small recipe + teacher imatrix
  (core 12,024,321,312 B; KLD 0.139446 vs released small 0.146756, top-1
  87.13%, PPL ratio 1.0820).
- Budget = released small body 12,853,803,360 B − core − pure-Q4_K MTP
  (485,741,632 B) = 343,740,416 B. Options measured on small:
  - tail20 gate/up IQ2_XS→IQ2_S (`quality-teacherim` donors, same imatrix)
    +335,544,320 B → KLD **0.121306** (Δ -0.01814 vs small baseline), top-1
    88.27%, PPL ratio 1.0670; fits without shared save (body full
    12,845,607,232 B ≤ release small).
  - tail20 down IQ2_S→IQ3_XXS (same bytes) → KLD 0.130029 (Δ -0.00942).
  - `small-D1` adds shared-Q6 + 4 early gate/up tensors within the exact
    budget (core 12,362,945,792 B; full body 12,848,687,456 B, 5.1 MB
    smaller than released small): KLD 0.121476, top-1 88.33%, PPL ratio
    1.0685. PPL suite: Wiki 7.5594, C4 12.9100, GSM 1.6258, code 1.6256 —
    all better than released small (7.6044 / 13.0761 / 1.7187 / 1.6309).
- Small-D1 remains behind quality (KLD 0.1215 vs 0.0702; PPL still between
  small and quality); it is a preliminary capability-preserving small-budget
  point, not yet capability-gated.

## 5b. Preliminary codec simulation (single high-load expert)

`scripts/codec_sim.py` evaluated diagonal-Hessian-weighted relative error on
layer 20 gate expert 5 (router count 32,908), using teacher activation energy
per input channel:

| codec | weighted rel. error | notes |
|---|---:|---|
| actual IQ2_S | 6.00e-2 | baseline donor |
| actual IQ3_XXS | 3.13e-2 | +0.5 bpw |
| actual IQ3_S | 1.80e-2 | +0.875 bpw |
| scalar 2-bit asym / learned 4-level scalar | 3.09e-1 / 1.28e-1 | far worse than IQ2_S |
| scalar 3-bit asym / learned 8-level scalar | 5.64e-2 / 4.22e-2 | still worse than IQ3_XXS |
| Hadamard-32 + scalar 2-bit/3-bit | 2.91e-1 / 5.28e-2 | small gain only |
| IQ2_S + low-rank fp16 residual r2/r4/r8/r16 | 5.94/5.89/5.78/5.56e-2 | +0.08..0.62 bpw for tiny error drop |

Read: the existing IQ codecs are strong learned/lattice codecs; naive
scalar-grid, Hadamard-scalar, or low-rank sidecar ideas are not competitive
per byte. Any new codec prototype should target lattice/trellis-style block
codes (or a much better learned block codebook) and be tested against actual
IQ2_S/IQ3_XXS weighted loss before runtime work.

## 6. Artifacts (all local under `work/facet-capability/`)

- Scripts: `scripts/teacher_stream.py`, `teacher_logits.py`,
  `analyze_teacher_stats.py`, `summarize_teacher_stats.py`, `candtool.py`,
  `build_donor.py`, `candidate_pipeline.py`, `eval_kl.py`, `paired_analyze.py`,
  `alloc_search.py`, `eval_ifeval_fails.py`, `run_full_ifeval.sh`,
  `extract_mtp.py`.
- Data: `data/imatrix-teacher.gguf`, `data/teacher-eval-32x512.kld`,
  `data/teacher-eval-8x512.kld`, `data/calib_windows.npz`,
  `data/eval_windows.npz`, `calib/stats/`, `calib/boundaries/`.
- Donors: `donors/{gateup-iq3xxs,gateup-late20-iq3s,down-iq3s,down-iq4xs,dense-q8,dense-q5k,embhead-q6,shared-q6k,hc-q6}.gguf` + metas.
- Candidate bodies:
  - `cands/D3-tail20-iq3s-MTPQ4K.gguf` (selected quality finalist, full package body; sha256 `79086648cd68a961d9bb86942edaa26195415c467481ad14a7abfecc3624430f`)
  - `cands/D3-tail20-iq3s.gguf` (core, no MTP)
  - `cands/E-mixed-budget-MTPQ4K.gguf`, `cands/E-mixed-budget.gguf`
  - `cands/small-D1-MTPQ4K.gguf` (sha256 `837654a2470267a75873f7d7f6b3246c3da13548b1ff330b53b62a537398bce2`), `cands/small-D1.gguf`
  - `cands/quality-teacherim.gguf`, `cands/small-teacherim.gguf` (baselines)
  - `mtp/mtp-head-q4k-pure.gguf` (MTP Q4_K head used for fusion)
- Results: `results/kl-*.json/log`, `results/*.kl.json/log`,
  `results/paired-summary.txt`, `results/alloc_search.json`,
  `results/*.ifeval-summary.json`, `results/ifeval-full-D3/`,
  `results/ppl-D3/`, `results/ppl-small-D1/`, `results/SHA256SUMS.txt`.

## 7. Recommended next steps

1. Run the matched strong-gate generation battery (AIME-30 / MATH-500 /
   GPQA / HS+WG / tools, plus IFEval cap-extension) for D3 before any
   promotion or push; full raw IFEval-541 tied quality, so capability gains
   still need a generative gate that resolves small/medium effects.
2. Capability-focused calibration ablation: isolate teacher imatrix vs
   HC-Q8 floor vs MTP-Q4K effects, and understand why failure-set rescue
   churned against a tied full-IFEval score; allocation objective should
   include full pass+fail flip labels rather than only KL/PPL or fail-only
   recall.
3. Properly resourced MACaQ-R/local-Hessian code refinement using stored
   layer-boundary activations; codec simulations (learned grids / vector /
   rotation / residual correction) before any runtime work.
4. Small-budget allocation search targeted at the competitor ~23.4 GB package
   (Q8 mmproj + Q4 MTP + teacher calibration + optimized expert allocation).

## 8. Strata strong-gate battery for D3 (2026-12-28/29)

Update: recommended step 1 is complete for D3 via Strata (`q4facet` HIP, GPU1
only, stock single-pass, top-12, released `Q4_0_G128` PLE table and F16 mmproj).
All outputs and scripts are under `strata-D3/` and `scripts/`; no frozen assets
were edited and nothing was pushed/uploaded.

### Strata setup / protocol

- D3 pack: `qwen4_split_gguf.py` trunk40 (1021 tensors), `iq_pack.py
  --compat-bf16` (901 index tensors, 252 native; IQ2_S early / IQ3_S late gate+up,
  IQ3_XXS down, Q6_K shared experts), MTP runtime from D3's pure-Q4_K `blk.40`
  (`prep/mtp-rt-blk40`), uniform 40x256 expert profile, D3 tokenizer.
- Generation configs: `config-D3-fast-64kctx.json` (64K context for 32K-cap
  tasks), `config-D3-fast-96kctx.json` (96K for reasoning100-64K),
  `config-D3-ifeval.json` (16K, `reasoning_effort: off`),
  `config-D3-vision.json` (8K, CPU `strata-vision`, `min_tokens=1024`,
  `max_tokens=2116` matching Loom's effective mmproj settings). Engine:
  `STRATA_RDNA23=1`, MTP `--spec 8`, int8 KV, `--mmap-experts`, direct PLE,
  loop adapter omitted. Generation runners send the frozen protocol
  (temperature 1.0 / top-p 0.95 / top-k 20 / xhigh or high / thinking on) and
  grade sequentially on the main thread (`strata_hard_eval.py`); IFEval uses
  the frozen lm-eval wrapper (thinking off, 1024 cap) and Vision uses the frozen
  `vision150_eval.py`. Strata's server has an answer-room thinking budget
  (24,576 of 32,768 tokens; 49,152 of 65,536), so D3 produced **zero
  `finish_reason=length` caps** on AIME/MATH/GPQA/reasoning100/coding/Vision.
- PPL: `strata_ppl_logpos.py` (one resident `--serve` engine, `--short-read`,
  `STRATA_LOGPOS` teacher-forced target log-probs, exact env
  `STRATA_RDNA23=1 STRATA_RDNA23_EXACT=1`, fp16 KV) on the frozen 4 corpora.
  It reproduces Loom's D3 PPL closely (WikiText-2 7.3003 vs Loom 7.3009),
  validating tokenization/scoring.
- HS/WG: `strata_choice_eval.py` scores the same 1000 selected tasks as Loom
  (mt19937(1) task selection, same context/ending tokenization and
  common-prefix scoring) through the same teacher-forced log-prob path.
- Tools grading is the frozen grader plus the same state-correct diagnostic
  used in the quality audit (accept `==`/`eq`/`equals`/`is` aliases for
  `where_op` on tabular tasks). Coding is frozen `run_code` plus the
  language-aware Python/C++ diagnostic. Math/reasoning wrong answers were
  audited manually for extractor salvage (no caps were hit, so no cap reruns
  were needed for those tasks). IFEval capped strict failures (18 of 50 capped)
  were rerun at 4096 with the same Strata server/thinking-off config
  (`rerun_d3_ifeval_caps.sh`): 12/18 solved strict and loose.

### Results (D3 Strata vs frozen Loom references)

| gate | D3 Strata | quality (Loom) | small (Loom) | D3 vs quality |
|---|---:|---:|---:|---|
| PPL WikiText-2 test 200x512 | **7.3003** | 7.4728 | 7.6044 | −2.31% |
| PPL C4-val 50x512 | **12.4539** | 12.7687 | 13.0761 | −2.47% |
| PPL GSM8K-train 50x512 | **1.5865** | 1.6153 | 1.7187 | −1.78% |
| PPL code-eval 50x512 | **1.6072** | 1.6229 | 1.6309 | −0.97% |
| HellaSwag1000 | **82.2%** | 81.7% | 80.3% | 21–16 flips, p=.51 (vs small p=.008) |
| WinoGrande1000 | 73.8% | 73.9% | 74.3% | 51–52 flips, p=1.0 |
| AIME-30 32K xhigh | **23/30** (0 caps, mean 10,187 tok) | 21 raw / **23 effective** | 20 raw / 20 effective | 3–3 flips, p=1.0 |
| MATH-500-100 32K xhigh | 86 raw + 12 extractor salvage = **98/100** (0 caps) | 92 seq+7 salvage+1 cap = **100** | 89+7=96 | 0–2 flips, p=.50 |
| GPQA-Diamond 198 32K xhigh | **176/198 (88.9%)**, 0 caps, mean 5,437 tok | 152 raw / **161 effective** | 152 raw / 160 effective | +19/−4 flips, p=.0026* |
| reasoning100-64K xhigh | 81 raw + 5 salvage = **86/100** (0 caps, mean 12,261 tok) | 80+5+3 cap = **88/100** | 74+7+7 = **88/100** | +6/−8 flips, p=.79 |
| coding25 32K high | 7/25 frozen (0 caps); **8/25 language-aware diagnostic** | 5 frozen; 9 non-cap +1 cap = **10 diag** | 4 frozen; 7+2 = **9 diag** | 1–3 flips, p=.625 |
| IFEval-541 raw / cap-extended | **436/541 strict, 455 loose** raw; **448 strict, 467 loose** after 18 strict-fail caps →4096 (12 solved) | 435/454 raw; **446/465** effective | 428/444 raw; **445/460** effective | effective strict +2, 40–38 flips p=.91; loose +2, 33–31 p=.90 |
| tools100 strict | 53/100 (calendar 19, files 0, api 14, approval 20, tabular 0) | 59 (20/0/16/20/3) | 62 | 1–7 flips, p=.07 (vs small 0–9, p=.004) |
| tools100 state-correct diagnostic | **73/100** (tabular 20/20 after op aliases) | **76** | 75 | 1–4 flips, p=.375 (vs small 3–5, p=.73) |
| Vision150 F16 (Strata CPU reader) | **137/150** (DocVQA 50, ChartQA 47, MMMU 40), 0 caps | 132 raw / **142 effective** (14 caps, 10 solved) | 131 raw / 143 effective | raw +6/−1 p=.125; vs quality effective +1/−6 p=.125 |

`*` Engine policy is not identical on capped tasks: Strata wraps thinking and
always reserves answer room, so D3's zero caps vs Loom quality's 6 AIME / 28
GPQA / 14 Vision caps accounts for part of the GPQA/Vision gap; quality's
cap-corrected numbers are shown alongside. Even against cap-corrected quality,
D3's GPQA result is +15/198 (p=.0026) and it remains statistically tied or
better on AIME, reasoning100, IFEval, HS/WG and PPL; its small deficits are
MATH −2 items (both genuine model errors; quality 100 after cap/salvage),
coding diagnostic −2, tools state-correct −3, Vision cap-corrected −5, all
non-significant. D3 remains smaller than the released quality package by
4,734,976 B with the same table/mmproj.

### Per-task timings (Strata, GPU1)

AIME-30 27.3 min (Loom quality 117.4); MATH-100 9.1 min (34.9); tools100
11.5 min (18.9); IFEval-541 41.4 min (23.0; lm-eval serializes requests on
Strata's single sequence); Vision150 38.4 min (10.3; CPU picture reader);
coding25 50.1 min (115.7); GPQA-198 113.1 min (460.0); reasoning100-64K
107.9 min (656.1); PPL 4-domain log-pos ~15 min total; HS/WG 29.1 min total.

### Artifacts

- `strata-D3/prep/` (D3 trunk, pack, MTP runtime, tokenized frozen corpora);
  `strata-D3/config-*.json`; `strata-D3/results/raw/` (all raw JSONL/samples);
  `strata-D3/results/caps/` (IFEval cap reruns + coding audit);
  `strata-D3/results/ppl/`, `strata-D3/results/choice/`;
  `strata-D3/results/summary-D3-strata.json` and `.txt`.
- Scripts: `scripts/run_strata_battery.py`, `strata_hard_eval.py`,
  `strata_ppl_logpos.py`, `strata_choice_eval.py`, `build_d3_strata_summary.py`,
  `rerun_d3_ifeval_caps.sh`, `audit_d3_coding.py`, `run_d3_ppl.sh`.


## 9. Small checkpoint candidates: Strata strong-gate battery (2026-12-29..31)

Two small-refresh candidates were built from the same teacher pass/calibration
and pure-Q4_K MTP head as D3; both keep top-12, the released table and F16
projector. Both were gated through the same Strata `q4_facet` battery used for
D3 (stock single-pass, top-12, MTP `--spec 8`, fast RDNA23, FP16 KV; GPU1).

- **`small-tail20-gateupS-MTPQ4K`** (tested first):
  body 12,845,607,264 B, sha256
  `43e9bb5532a8d45714dbef3c5b4fce3a9afe0ec9a56bec70f92496f8f0ee1b68`;
  package 24,305,127,776 B with table + F16 mmproj (8,196,096 B smaller than
  current small). Recipe: teacher imatrix; gate/up IQ2_S layers 20-39,
  IQ2_XS layers 0-19; down IQ2_S; shared Q8_0; HC Q8_0 floor; Q6_K
  dense/attention/SSM; Q5_K emb/head; pure Q4_K MTP.
- **`small-D1-MTPQ4K`** (tested second):
  body 12,848,687,456 B, sha256
  `837654a2470267a75873f7d7f6b3246c3da13548b1ff330b53b62a537398bce2`;
  package 24,308,207,968 B with table + F16 mmproj (5,115,904 B smaller than
  current small; 3,080,192 B larger than tail20). Recipe: teacher imatrix;
  gate/up IQ2_S layers 18-39, IQ2_XS layers 0-17; down IQ2_S; shared Q6_K;
  HC Q8_0 floor; Q6_K dense/attention/SSM; Q5_K emb/head; pure Q4_K MTP.

### Results

| gate | small-tail20 (Strata) | small-D1 (Strata) | current small (Loom ref) | D3 quality (Strata) |
|---|---:|---:|---:|---:|
| WikiText-2 test PPL | 7.5582 | 7.5683 | 7.6044 | 7.3003 |
| C4-val PPL | 12.9291 | 12.9056 | 13.0761 | 12.4539 |
| GSM8K-train PPL | 1.6314 | 1.6338 | 1.7187 | 1.5865 |
| code-eval PPL | 1.6236 | 1.6265 | 1.6309 | 1.6072 |
| HellaSwag1000 | 81.6% | 81.1% | 80.3% | 82.2% |
| WinoGrande1000 | 74.0% | 73.0% | 74.3% | 73.8% |
| AIME-30 32K xhigh | 18/30 raw (0 caps) | 22/30 raw (0 caps) | 20/30 cap-ext | 23/30 |
| MATH-500-100 32K xhigh | 99/100 (91 raw + 8 salvage) | 98/100 (91 raw + 7 salvage) | 96/100 cap-ext | 98/100 |
| GPQA-Diamond 198 32K xhigh | 169/198 (85.35%) | 166/198 (83.84%) | 160/198 cap-ext | 176/198 |
| reasoning100 64K xhigh | 84/100 (79 raw + 5 salvage) | 87/100 (81 raw + 6 salvage) | 88/100 cap-ext | 86/100 |
| IFEval-541 strict / loose | 433/457 = 80.04% / 84.47% | 444/462 = 82.07% / 85.40% | 445/460 = 82.26% / 85.03% | 448/467 = 82.81% / 86.32% |
| Vision150 F16 | 139/150 (50/48/41; 0 caps) | 135/150 (134 raw + 1 cap solved; 49/47/39) | 143/150 cap-ext | 137/150 |
| tools100 strict / state-correct diag | 58 / 75 | 57 / 72 | 62 / 75 | 53 / 73 |
| coding25 frozen / language-aware diag | 5 / 7 | 5 / 6 | 4 frozen / 9 diag cap-ext | 7 / 8 |

Teacher KL on the same local 32x512 eval-disjoint slice: tail20 0.121306
(top-1 88.27%, PPL ratio 1.0670); D1 0.121476 (top-1 88.33%, PPL ratio
1.0685); current small 0.146756; D3 0.070220.

### Audits

- **tail20:** zero length caps on AIME/MATH/GPQA/reasoning/coding/Vision;
  MATH +8 prose/extractor salvage (91->99; 1 genuine wrong); reasoning +5
  salvage (79->84; 16 wrong); 37 IFEval responses at capped length, 18
  strict-fail caps rerun at 4096 (10 solved strict, 11 loose) -> 433/457;
  tools state-correct 75 (tabular 19/20 after op aliases); coding diagnostic 7.
  AIME: 3 responses state the correct unboxed final after a boxed intermediate
  (aime2025:3,9,28; 21/30 diagnostic); primary table keeps raw 18/30 to match
  the D3 audit protocol.
- **D1:** 25 IFEval strict-fail caps rerun at 4096 (15 solved strict/loose,
  2 loose lost) -> 444/462; Vision had one capped MMMU item
  (`vision:mmmu:validation_Math_13`), solved at 4096 -> 135/150; MATH +7
  salvage (91->98; 2 genuine wrong: intermediate_algebra/690 and
  precalculus/1201); reasoning +6 salvage (81->87; 13 genuine wrong); tools
  state-correct 72; coding diagnostic 6. AIME: one prose-final candidate
  (aime2025:29; 23/30 diagnostic); primary table keeps raw 22/30.

### Paired statistics and decision

- **tail20 vs current small:** no significant difference after cap/salvage
  correction. GPQA +9 items (16/7 flips, p=.093); MATH +3 (3/0, p=.25);
  AIME -2 (3/5, p=.727); reasoning100 -4 (5/9, p=.424); IFEval strict -12
  (30/42, p=.194), loose -3 (31/34, p=.804); Vision -4 (1/5, p=.219); tools
  strict -4 (1/5, p=.219), tools state-correct tied 75/75 (3/3, p=1.0);
  coding diagnostic -2 (1/3, p=.625). PPL better on all four domains; HS
  81.6 vs 80.3, WG 74.0 vs 74.3 (candidate vs D3: HS 19/25 flips p=.45;
  WG 75/73 flips p=.93).
- **D1 vs current small:** only significant difference is **Vision150 -8
  items** (135 vs 143 cap-extended; 0/8 flips, p=.00778). GPQA +6 (p=.286),
  AIME +2 (p=.727), MATH +2 (p=.625), reasoning -1 (p=1.0), IFEval strict
  -1 (p=1.0) / loose +2 (p=.904), tools state-correct -3 (p=.508), coding
  diagnostic -3 (p=.25). PPL better on all four domains; HS 81.1 vs 80.3,
  WG 73.0 vs 74.3.
- **D1 vs tail20:** no significant difference; D1 is higher on AIME (+4
  items, p=.289), reasoning (+3, p=.508) and IFEval strict (+11, p=.161);
  tail20 is higher on three PPL domains, HS/WG, MATH, GPQA, Vision, tools,
  coding and is 3,080,192 B smaller.
- **Decision (2026-12-31):** neither candidate is promoted. Current small
  remains unchanged; D1 shows a significant Vision regression and no overall
  gain, while tail20 is only 8.2 MB smaller and mixed on capability. The
  remaining low-risk small option is the zero-core-change `small-MTP-Q4K +
  Q8 projector` package (23.601 GB, -0.712 GB), subject to full matched
  Vision150 validation of the Q8 projector.

## 10. Current status and next step (2026-12-31)

- **Quality:** D3 is released and current; GitHub and HF documentation/evidence
  are pushed.
- **Small:** current small remains the release. tail20/D1 full-gate evidence is
  archived in `facet-repo/results/small-refresh-2026-12/`; the public summary is
  in `facet-repo/docs/research/2026-12-session-report.md` and
  `facet-repo/docs/selection.md` §12.
- **Next:** validate full Vision150 F16-vs-Q8 for the existing zero-core-change
  small shrink (`small-MTP-Q4K + Q8 mmproj`, 23.601 GB package); promote only
  if Vision capability is preserved.
