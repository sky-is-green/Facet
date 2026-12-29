# Previous-quality strong gate, failure audit, and cap corrections (2026-12-24..26, archived)

> **Archived:** this report covers the **previous quality** point
> (`IQ2_S/IQ3_XXS`, F16 MTP), superseded by D3 on 2026-12-29. Current results
> are in [`strong-gate.md`](strong-gate.md).

This is the cap-extended, harness-audited comparison of the two released points
at that time (`small` and previous `quality`). Raw outputs, cap reruns, audit records and scripts are
under [`results/strong-gate/`](../results/strong-gate/) and
[`scripts/strong-gate/`](../scripts/strong-gate/).

## 1. Protocol

Single RX 7900 XT 20 GB (GPU1); Loom `build-hip-release`; release Q4_G128 PLE
table and F16 mmproj where used. Frozen evaluation assets under `eval/` were
not modified.

- **PPL**: WikiText-2 test 200x512; C4-val 50x512; GSM8K-train 50x512;
  code-eval 50x512.
- **AIME-30** (25 AIME 2025 + 5 HMMT 2024): 32K cap, `xhigh`, temp 1.0,
  top-p .95, top-k 20, concurrency 3.
- **MATH-500-100** fixed stratified subset: same 32K xhigh protocol.
- **GPQA-Diamond 198**: 32K xhigh. Uses the public MC mirror
  `hendrydong/gpqa_diamond_mc` because official `Idavidrein/gpqa` is gated.
- **reasoning100-64K**: 64K xhigh, two slots.
- **coding25**: fixed 25-item stratified subset, 32K, thinking high.
- **IFEval-541**: thinking off, 1024-token generation cap, temperature 0.
- **tools100**: 16K, thinking high; state-tool environment.
- **Vision150**: F16 mmproj, 1024-token answers, temperature 0.

## 2. Harness corrections applied before scoring

The audit found evaluation-harness defects that changed stored scores; frozen
assets were not edited. Details and per-item evidence:
[`QUALITY-FAILURE-AUDIT.md`](../results/strong-gate/quality-audit/QUALITY-FAILURE-AUDIT.md).

1. **`math_verify 0.9.0` thread bug**: `parse()` refuses to run inside worker
   threads and silently fell back to exact string equality. All reasoning/math
   answers were regraded sequentially on the main thread; `grade_math` + manual
   extraction salvage recovered symbolic answers and prose-only final answers.
2. **Coding grader**: the frozen runner only executes Python and its fence regex
   breaks on `cpp` fences / multiple fences. Language-aware diagnostics recover
   Python and C++ submissions; coding scores below are labeled **diagnostic**.
3. **Tools**: failures include recoverable invalid tool-op guesses and a
   manifest self-inclusion ambiguity; strict stored scores are shown alongside
   the state-correct diagnostic.
4. **Token caps**: capped items were continued from the exact truncated prefix
   with `llama_tokenizer`/`continue_final_message` (+32K) for
   AIME/MATH/GPQA/reasoning/coding, or rerun at 4096 for Vision/IFEval. All
   cap outcomes are counted explicitly below (not treated as correct).
5. **Arms**: only the two released points, `small` and `quality`, are reported.

## 3. Final cap-extended scores

### Perplexity and no-cap gates

| gate | small | quality | better |
|---|---:|---:|---|
| WikiText-2 test PPL 200x512 | 7.6044 ±0.090 | **7.4728 ±0.088** | quality |
| C4-val PPL 50x512 | 13.0761 ±0.340 | **12.7687 ±0.332** | quality |
| GSM8K-train PPL 50x512 | 1.7187 ±0.026 | **1.6153 ±0.022** | quality |
| code-eval PPL 50x512 | 1.6309 ±0.020 | **1.6229 ±0.019** | quality |
| HellaSwag1000 | 80.3% | **81.7%** | quality |
| WinoGrande1000 | 74.3% | 73.9% | tie/noise |
| IFEval strict / loose (541, cap-extended) | 445 / 460 | **446 / 465** | quality |
| Vision150 F16 (cap-extended) | **143/150** | 142/150 | small |
| tools100 stored strict | **62/100** | 59/100 | small |
| tools100 state-correct diagnostic | 75/100 | **76/100** | quality |
| coding25 language-aware diagnostic | 9/25 | **10/25** | quality |

PPL differences are small but consistently favor quality; capability gates are
much closer after cap correction than the stored-run tables suggested.

### Reasoning capabilities (cap-extended)

| task | arm | base corrected (+salvage) | caps | cap solved | final correct | still capped | final wrong |
|---|---|---:|---:|---:|---:|---:|---:|
| AIME-30 32K | small | 20 | 4 | 0 | **20/30** | 4 | 6 |
| AIME-30 32K | quality | 21 | 6 | 2 | **23/30** | 4 | 3 |
| MATH-500-100 | small | 96 (89+7) | 0 | 0 | **96/100** | 0 | 4 |
| MATH-500-100 | quality | 99 (92+7) | 1 | 1 | **100/100** | 0 | 0 |
| GPQA-Diamond 198 | small | 152 | 29 | 8 | **160/198** | 19 | 19 |
| GPQA-Diamond 198 | quality | 152 | 28 | 9 | **161/198** | 17 | 20 |
| reasoning100 64K | small | 81 (74+7) | 14 | 7 | **88/100** | 7 | 5 |
| reasoning100 64K | quality | 85 (80+5) | 10 | 3 | **88/100** | 7 | 5 |

Coding diagnostic after cap continuation: small 9/25 (11 still capped, 5 wrong;
2 of 14 caps solved), quality 10/25 (11 still capped, 4 wrong; 1 of 13 solved).
Stored frozen coding strict was 4/25 and 5/25; the frozen grader should be
replaced before publishing a headline coding score.

### Exact paired comparisons (quality vs small, final effective)

| task | quality-only | small-only | Δ | exact two-sided p |
|---|---:|---:|---:|---:|
| AIME-30 | 4 | 1 | +10.0 pt | 0.375 |
| MATH-500-100 | 4 | 0 | +4.0 pt | 0.125 |
| GPQA-Diamond 198 | 11 | 10 | +0.51 pt | 1.0 |
| reasoning100 64K | 4 | 4 | 0 | 1.0 |
| coding25 diagnostic | 3 | 2 | +4.0 pt | 1.0 |
| Vision150 F16 | 0 | 1 | −0.67 pt | 1.0 |
| IFEval strict | 43 | 42 | +0.18 pt | 1.0 |
| IFEval loose | 39 | 34 | +0.92 pt | 0.64 |
| tools100 stored strict | 3 | 6 | −3.0 pt | 0.508 |

**Read:** quality keeps a modest numerical edge on AIME/MATH and PPL; GPQA,
reasoning100, IFEval, Vision and diagnostic coding are statistically tied or
mixed. No gate shows a significant quality-over-small win after cap correction
and harness repair; both remain released points.

## 4. Artifacts

- Final summary: [`final-corrected-summary.json`](../results/strong-gate/quality-audit/final-corrected-summary.json)
- Failure audit: [`QUALITY-FAILURE-AUDIT.md`](../results/strong-gate/quality-audit/QUALITY-FAILURE-AUDIT.md)
- Raw base results: `results/strong-gate/{small,quality}/`
- Cap reruns: `results/strong-gate/{small-caps,quality-caps}/`
- Quality-plus partial precision-headroom ablation: [`quality-plus.md`](quality-plus.md)
- Overthinking-bias exploratory results: [`overthinking.md`](overthinking.md)
- Calibration/allocation experiments and proxy bake-off: [`calibration-allocation.md`](calibration-allocation.md)

## 5. Remaining measurement blocker (at the time)

Teacher-relative KL / top-1 vs BF16/FP8 was not measured in this 2026-12-26
archive: the local 20 GB GPU / 30 GB host RAM could not hold teacher and
student logits together. It was later measured for D3, previous quality and
small on the local eval-disjoint 32-window slice (D3 KL 0.070220 / top-1
90.81%); see [`strong-gate.md`](strong-gate.md) §3. Full-corpus KL remains
open.
