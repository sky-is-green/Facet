# Small-D1 Strata strong-gate report (2026-12-30/31)

Candidate: `cands/small-D1-MTPQ4K.gguf`
- body 12,848,687,456 B; sha256 `837654a2470267a75873f7d7f6b3246c3da13548b1ff330b53b62a537398bce2`
- recipe: teacher imatrix; gate/up IQ2_S layers 18-39, IQ2_XS 0-17; down IQ2_S; shared Q6_K; HC Q8_0 floor; Q6_K dense/attention/SSM; Q5_K emb/head; pure Q4_K MTP; top-12.
- package with release table + F16 mmproj: 24,308,207,968 B (5,115,904 B smaller than current small; 3,080,192 B larger than small-tail20).

## Results (Strata q4_facet, GPU1, stock single-pass, top-12, MTP --spec 8)

| gate | small-D1 (Strata) | small-tail20 (Strata) | current small (Loom ref) | D3 quality (Strata) |
|---|---:|---:|---:|---:|
| WikiText-2 test PPL | 7.5683 | 7.5582 | 7.6044 | 7.3003 |
| C4-val PPL | 12.9056 | 12.9291 | 13.0761 | 12.4539 |
| GSM8K-train PPL | 1.6338 | 1.6314 | 1.7187 | 1.5865 |
| code-eval PPL | 1.6265 | 1.6236 | 1.6309 | 1.6072 |
| HellaSwag1000 | 81.1% | 81.6% | 80.3% | 82.2% |
| WinoGrande1000 | 73.0% | 74.0% | 74.3% | 73.8% |
| AIME-30 32K xhigh | 22/30 raw (0 caps) | 18/30 raw (0 caps) | 20/30 cap-ext | 23/30 |
| MATH-500-100 32K xhigh | 98/100 (91 raw + 7 salvage) | 99/100 (91 raw + 8 salvage) | 96/100 cap-ext | 98/100 |
| GPQA-Diamond 198 32K xhigh | 166/198 (83.84%, 0 caps) | 169/198 (85.35%) | 160/198 cap-ext | 176/198 |
| reasoning100 64K xhigh | 87/100 (81 raw + 6 salvage) | 84/100 (79 raw + 5 salvage) | 88/100 cap-ext | 86/100 |
| IFEval-541 strict / loose | 444/462 = 82.07% / 85.40% (25 caps rerun, 15 solved; 2 loose lost) | 433/457 = 80.04% / 84.47% | 445/460 = 82.26% / 85.03% | 448/467 = 82.81% / 86.32% |
| Vision150 F16 | 135/150 (134 raw + 1 cap solved; DocVQA 49, ChartQA 47, MMMU 39) | 139/150 | 143/150 cap-ext | 137/150 |
| tools100 strict / state-correct diag | 57 / 72 | 58 / 75 | 62 / 75 | 53 / 73 |
| coding25 frozen / language-aware diag | 5 / 6 | 5 / 7 | 4 frozen / 9 diag cap-ext | 7 / 8 |

Teacher KL (pre-gate, same 32x512 slice): 0.121476 (tail20 0.121306; small 0.146756; D3 0.070220).

## Paired comparisons: D1 vs current small (effective, exact two-sided McNemar)

- AIME +2 items (5/3 flips, p=.727)
- MATH +2 (3/1, p=.625)
- GPQA +6 (14/8, p=.286)
- reasoning100 -1 (6/7, p=1.0)
- IFEval strict -1 (37/38, p=1.0); loose +2 (35/33, p=.904)
- **Vision150 -8 items (0/8 flips, p=.0078)**
- tools strict -5 (2/7, p=.180); state-correct -3 (3/6, p=.508)
- coding diagnostic -3 (0/3, p=.25)
- HellaSwag +0.8 pt (81.1 vs 80.3); WinoGrande -1.3 pt (73.0 vs 74.3)

## Paired comparisons: D1 vs tail20 (effective)

- AIME +4 items (6/2 flips, p=.289)
- MATH -1 (1/2, p=1.0)
- GPQA -3 (11/14, p=.69)
- reasoning100 +3 (6/3, p=.508)
- IFEval strict +11 items (31/20, p=.161); loose +5 (30/25, p=.59)
- Vision150 -4 (1/5, p=.219)
- tools strict -1 (4/5, p=1.0); state-correct -3 (2/5, p=.453)
- coding diagnostic -1 (2/3, p=1.0)
- HS 811 vs 816 (5/10, p=.302); WG 730 vs 740 (30/40, p=.282)

## Audit notes

- MATH salvage (7): algebra/109, number_theory/342, number_theory/488, number_theory/914, prealgebra/2019, precalculus/452, precalculus/695. Genuine wrong: intermediate_algebra/690 (gave -12,75 vs -4,43), precalculus/1201 (7 vs 11).
- reasoning salvage (6): hmmt2024:9, hmmt2024:18, hmmt2024:27, hmmt2024:29, hmmt2025:7, hmmt2025:25; 13 genuine wrong.
- AIME: raw 22/30. Separately one response (aime2025:29) ends with correct 240 after the extractor took a formula; not included in primary AIME score to match D3 protocol.
- IFEval: raw 429/541 strict, 449 loose; 42 capped-like, 25 strict failures rerun at 4096; 15 solved strict/loose, 2 loose lost; effective 444/462.
- Vision: 134 raw; one MMMU cap (`vision:mmmu:validation_Math_13`) rerun at 4096 solved -> 135/150.
- tools state-correct 72; coding language-aware diagnostic 6.

## Verdict

D1 is not better than tail20 overall. It improves AIME, reasoning100, and IFEval strict versus tail20, but is slightly worse on PPL (except C4), HS/WG, MATH, GPQA, Vision, tools, and coding, and is 3.08 MB larger. Against current small it stays statistically tied except for a **significant Vision150 regression** (135 vs 143 cap-extended, p=.0078); PPL is modestly better and GPQA/AIME/MATH are numerically higher. Tail20 remains the better of the two small candidates, though neither is a clear promotion over current small.
