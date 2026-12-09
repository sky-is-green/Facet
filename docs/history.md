# History and decisions

## What this release is

An own imatrix quantization of `Qwen4-35B-A3B-FP8`, built to test whether a
careful IQ2/IQ3 mix plus a full Q4_G128 PLE table and an F16/Q8 MTP head could
beat the available IQ2_S/IQ3_XXS points at a smaller total size.

The answer: yes on total size, at IQ2_S-class PPL, and the smaller body needs
12 experts/token to hold the hard screen. That is the A4B class.

## Timeline

1. **ISTA comparison.** ISTA IQ2_S and IQ3_XXS were the reference points. The
   own table (Q4_G128, full 160M rows) was the first win: it matches or beats
   the stock tables at 10.56 GB and keeps the table off the GPU.
2. **Own expert mix.** IQ2_S gate/up plus IQ3_XXS down, Q6_K body, Q5_K
   token/head, Q8_0 shared, F16 router. 15.00 GB body, PPL 8.9543 at top-8.
3. **Top-k sweep.** Top-12: 8.4371 PPL, 81.3% HS, 19/30 AIME. Top-16:
   8.4393, no gain. Top-20+ degrades. Top-12 is the quality default.
4. **Squeeze.** IQ2_XS gate/up plus IQ2_S down: 12.85 GB with the Q8 MTP head.
   Top-8 collapses to 14/30 AIME; top-12 gives 20/30, PPL 8.6939, HS 80.7%.
   The small experts need the extra active set.
5. **MTP.** The official 2026-12-08 head at F16 is the quality point (0.686
   acceptance at top-8, 5.40 s / 512; 0.652 at the baked top-12, 6.07 s / 512).
   The head is quantization-sensitive; Q8 loses
   about 0.10 on the quality body. On the small body Q8 is at least as good as
   F16 within noise and saves 0.81 GB, so Q8 ships there. MTP is 1.34-1.37x
   over no-spec on the small body.
6. **Vision.** The full 27-block F16 mmproj (0.90 GB) is exported separately
   and validated on the small point; the text body remains quantized. Vision150
   is 131/150 (DocVQA 50/50, ChartQA 48/50, MMMU 33/50; 15 MMMU items hit the
   1024-token cap).
7. **Decision layer.** The judge-prompt head catches 8/10 errors at AUC 0.860
   on the small body (internal experiment; no artifact in this release). The
   question-only k-controller does not work (AUC 0.473
   for top-8); the top-8/top-12 sets are nested and an oracle policy tops out
   at 21/30, one item over fixed top-12. Routing between 8 and 12 is closed.
8. **Loops.** The loop engine and per-pass k work. An always-on loop is PPL
   neutral against top-12 at +25% compute, so it is a gated mechanism, not an
   always-on quality lever. The per-layer 8/16 schedule is a free PPL/MTP gain
   at the same average expert count, but AIME 18/30, so it is an efficiency
   option only.
9. **Ternary and the family split.** The ternary TQ2/Q2_0_G128 container is
   validated on a 4-layer slice; full ternary quality and corrections are pod
   work. Scion remains the ternary family. The IQ quant release is Facet.

## Closed branches

- Top-k above 16 (dilutes the trained mixture).
- Question-only k routing (no signal for top-8).
- Always-on loop (PPL parity at +25% compute).
- Per-layer 8/16 as the quality default (AIME 18/30).
- Per-layer 4/16 and 12/8 (early layers need the experts).
- Recursive MTP training (did not beat the official F16 head).
- PLE pruning as the main lever (the full table is the quality point).

## Open

- Full Q2_0_G128 body with role-aligned scales, Hadamard absorption, and
  imatrix, plus the correction sidecar. Scion/ternary, pod work.
- A gated loop: run the loop only on items the judge head flags.
- The full 300-item/32k confirm set. Post-release confirmation (G3), not
  ternary work and not a flip gate.

Release gates for the public flip are in `release-gates.md`.
