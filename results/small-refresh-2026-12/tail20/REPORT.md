# Small-tail20 Strata strong-gate report (2026-12-29)

Candidate: `cands/small-tail20-gateupS-MTPQ4K.gguf`
- body 12,845,607,264 B; sha256 `43e9bb5532a8d45714dbef3c5b4fce3a9afe0ec9a56bec70f92496f8f0ee1b68`
- recipe: teacher imatrix; gate/up IQ2_S layers 20-39, IQ2_XS layers 0-19; down IQ2_S; shared Q8_0; HC Q8_0 floor; Q6_K dense/attention/SSM; Q5_K emb/head; pure Q4_K MTP; top-12.
- package with release table + F16 mmproj: 24,305,127,776 B (8,196,096 B smaller than current small).

## Results (Strata q4_facet, GPU1, stock single-pass, top-12, MTP --spec 8)

| gate | small-tail20 (Strata) | current small (Loom ref) | D3 quality (Strata) |
|---|---:|---:|---:|
| WikiText-2 test PPL | 7.5582 | 7.6044 | 7.3003 |
| C4-val PPL | 12.9291 | 13.0761 | 12.4539 |
| GSM8K-train PPL | 1.6314 | 1.7187 | 1.5865 |
| code-eval PPL | 1.6236 | 1.6309 | 1.6072 |
| HellaSwag1000 | 81.6% | 80.3% | 82.2% |
| WinoGrande1000 | 74.0% | 74.3% | 73.8% |
| AIME-30 32K xhigh | 18/30 (0 caps) | 20/30 cap-ext | 23/30 |
| MATH-500-100 32K xhigh | 99/100 (91 raw + 8 salvage; 0 caps) | 96/100 cap-ext | 98/100 |
| GPQA-Diamond 198 32K xhigh | 169/198 (85.35%; 0 caps) | 160/198 cap-ext | 176/198 |
| reasoning100 64K xhigh | 84/100 (79 raw + 5 salvage; 0 caps) | 88/100 cap-ext | 86/100 |
| IFEval-541 strict / loose | 433/457 = 80.04% / 84.47% (18 caps rerun, 10 solved) | 445/460 = 82.26% / 85.03% | 448/467 = 82.81% / 86.32% |
| Vision150 F16 | 139/150 (50/48/41; 0 caps) | 143/150 cap-ext | 137/150 |
| tools100 strict / state-correct diag | 58 / 75 | 62 / 75 | 53 / 73 |
| coding25 frozen / language-aware diag | 5 / 7 | 4 frozen / 9 diag (cap-ext) | 7 / 8 |

Teacher KL (pre-gate, same 32x512 slice): 0.121306 (small 0.146756; D3 0.070220).

## Paired comparisons: candidate vs current small (effective, exact two-sided McNemar)

- AIME 3/5 flips, -2 items (p=.727)
- MATH 3/0 flips, +3 items (p=.25)
- GPQA 16/7 flips, +9 items (p=.093)
- reasoning100 5/9 flips, -4 items (p=.424)
- IFEval strict 30/42 flips, -12 items (p=.194); loose 31/34, -3 (p=.804)
- Vision150 1/5 flips, -4 items (p=.219)
- tools strict 1/5 flips, -4 (p=.219); tools state-correct 3/3 flips (p=1.0)
- coding diagnostic 1/3 flips, -2 (p=.625)
- HellaSwag/WinoGrande: no paired small task records on hand; candidate values 81.6/74.0 vs small 80.3/74.3. Candidate vs D3: HS 19/25 flips p=.45; WG 75/73 p=.93.

## Audit notes

- MATH salvage (8): algebra/109, algebra/1184, counting/761, intermediate_algebra/860, number_theory/342, prealgebra/846, precalculus/452, precalculus/695. Genuine wrong: geometry/880.
- reasoning100 salvage (5): aime2025:28, hmmt2024:5, hmmt2024:9, hmmt2024:29, hmmt2025:8. Genuine wrong: 16.
- AIME: raw 18/30. Separately, 3 responses state the correct unboxed final after a boxed intermediate (aime2025:3 final 117; aime2025:9 final 81; aime2025:28 final n=104); not included in the primary score to match the D3 table protocol.
- IFEval: raw 423/541 strict / 446 loose; 37 responses at cap-like length, 18 strict failures rerun at 4096; 10 solved strict/11 loose (one loose-only); effective 433/457.
- Vision: 139/150 DocVQA 50/50, ChartQA 48/50, MMMU 41/50; zero caps.
- tools state-correct: tabular 19/20 after op aliases; strict 58.
- coding diagnostic: 7/25 (C++ recovered 2 items).

## Preliminary verdict

No significant regression vs current small after cap/salvage correction, but no significant win either. Better PPL across four domains, higher HS, stronger GPQA/MATH (within noise), matching tools state-correct; offset by lower AIME, reasoning100, IFEval, Vision, and coding diagnostic. Package is only 8.2 MB smaller. Capability parity is broadly maintained, but this is not a compelling small-checkpoint upgrade without a stronger reason (e.g. cleaner calibration + Q4 MTP refresh), and it does not approach D3 quality. Runtime 12 GB profile and MTP acceptance on the full candidate are not measured yet.
