# Stronger capability gate: D3 quality and small (2026-12-29)

This is the current cap-extended, harness-audited capability comparison of the
two released points: `small` (unchanged) and the new **`quality` = D3**
(`Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_S-IQ3_XXS.gguf`). D3 replaces the
previous quality body (archived comparison:
[`strong-gate-previous-quality.md`](strong-gate-previous-quality.md)).
Raw outputs, configs, audits and scripts are under
[`results/strong-gate-d3/`](../results/strong-gate-d3/) and
[`scripts/strong-gate-d3/`](../scripts/strong-gate-d3/).

## 1. Protocol

Single RX 7900 XT 20 GB (GPU1). D3 was evaluated through the default Strata
`q4_facet` engine (HIP): `STRATA_RDNA23=1`, MTP `--spec 8`, int8 KV,
`--mmap-experts`, release `Q4_0_G128` PLE table and F16 mmproj, stock
single-pass (no loop adapter), top-12 baked metadata. The small reference is
the frozen Loom strong-gate run (see `strong-gate-previous-quality.md`); PPL
reproduces the Loom D3 value within noise (WikiText-2 test PPL 7.3003 vs Loom
D3 7.3009). HS/WG were measured on Strata. Frozen evaluation assets under
`eval/` were not modified.

- **PPL** (Strata `--serve --short-read` + `STRATA_LOGPOS` teacher-forced target
  log-probs, fp16 KV, exact-parity flags): WikiText-2 test 200x512; C4-val
  50x512; GSM8K-train 50x512; code-eval 50x512.
- **AIME-30** (25 AIME 2025 + 5 HMMT 2024): 32K round cap, `xhigh`, temp 1.0,
  top-p .95, top-k 20, sequential.
- **MATH-500-100** fixed stratified subset: 32K, xhigh.
- **GPQA-Diamond 198**: 32K, xhigh; public MC mirror `hendrydong/gpqa_diamond_mc`.
- **reasoning100-64K**: 64K, xhigh.
- **coding25**: fixed 25-item stratified subset, 32K, thinking high.
- **IFEval-541**: thinking off, 1024-token cap, temperature 0; capped strict
  failures rerun at 4096 (18 items).
- **tools100**: 16K, thinking high; state-tool environment.
- **Vision150**: F16 mmproj, CPU `strata-vision` reader, image tokens
  `min_tokens=1024` / `max_tokens=2116`, 1024-token answers, temperature 0.

Strata's server reserves answer room in its thinking budget (24,576 of 32,768
tokens for 32K requests; 49,152 of 65,536 for reasoning100-64K), so D3
produced **zero `finish_reason=length` caps** on AIME/MATH/GPQA/reasoning/
coding/Vision. IFEval has no thinking budget and hit 1024 tokens on 50
responses; 18 of those were strict failures and were rerun at 4096.

## 2. Harness corrections and audit

- **Math/reasoning grading:** frozen `grade_math` was run sequentially on the
  main thread in the Strata runner. Extractor misses were audited by hand:
  D3 MATH had 12 salvage items (raw 86 -> effective 98/100; 2 genuine wrong);
  reasoning100 had 5 salvage items (raw 81 -> effective 86/100; 14 genuine
  wrong). No cap continuations were needed (zero caps).
- **IFEval caps:** 18 strict-fail capped items rerun at 4096 (same Strata
  server config, thinking off, temp 0): 12/18 solved strict and loose. 50 capped
  responses total (32 already passed strict); effective strict 448/541
  (82.81%), loose 467/541 (86.32%).
- **Coding:** frozen runner executes only Python; D3 7/25 frozen. The
  language-aware diagnostic checks Python/C++ fences and gives 8/25; no caps.
- **Tools:** frozen strict gives D3 53/100 (`files` manifest ambiguity and
  `tabular` operator-spelling guesses). Replaying tabular calls with
  `==`/`eq`/`equals`/`is` aliased to `=` makes all 20 tabular final states
  correct; state-correct diagnostic is 73/100 (small 75, previous quality 76).
  Files manifest ambiguity remains uncounted in the diagnostic.

## 3. Results

| gate | small (Loom strong gate) | **quality = D3 (Strata)** |
|---|---:|---:|
| WikiText-2 test PPL 200x512 | 7.6044 ±0.090 | **7.3003** |
| C4-val PPL 50x512 | 13.0761 ±0.340 | **12.4539** |
| GSM8K-train PPL 50x512 | 1.7187 ±0.026 | **1.5865** |
| code-eval PPL 50x512 | 1.6309 ±0.020 | **1.6072** |
| HellaSwag1000 | 80.3% | **82.2%** |
| WinoGrande1000 | 74.3% | 73.8% |
| AIME-30 32K xhigh | 20/30 | **23/30** (0 caps, mean 10,187 tok, 27.3 min) |
| MATH-500-100 32K xhigh | 96/100 | 98/100 (86 raw + 12 salvage; 0 caps) |
| GPQA-Diamond 198 32K xhigh | 160/198 | **176/198 (88.9%)** (0 caps) |
| reasoning100 64K xhigh | 88/100 | 86/100 (81 raw + 5 salvage; 0 caps) |
| coding25 32K high | 9/25 diagnostic | 8/25 diagnostic (7 frozen) |
| IFEval-541 strict / loose | 82.26% / 85.03% (445 / 460) | **82.81% / 86.32%** (448 / 467) |
| tools100 strict | 62/100 | 53/100 |
| tools100 state-correct diagnostic | 75/100 | 73/100 |
| Vision150 F16 | **143/150** (cap-extended, Loom) | 137/150 (Strata, 0 caps; 50/47/40) |

### Paired comparisons vs small

Exact two-sided McNemar on item-level effective correctness (D3 vs small):
AIME +3 items (5/2 flips, p=.45), MATH +2 (3/1, p=.63), GPQA +16
(21/5, p=.0025), reasoning100 −2 (6/8, p=.79), coding diagnostic −1
(1/2, p=1.0), IFEval strict +3 items (37/34, p=.81), loose +7 (35/28, p=.45),
Vision150 effective −6 (1/7, p=.070; D3 raw vs small raw 131: +6 items,
p=.070), tools state-correct −2 (3/5, p=.73). HS: D3-only 33 / small-only 14
(p=.0079). WG: 78/83 flips (p=.75). D3 leads on all four PPL domains.

### Teacher-relative KL pre-gate (separate 32-window slice)

D3 teacher KL to the FP16/FP8 teacher on the eval-disjoint 32x512 slice
(8,160 scored positions): **0.070220**, top-1 **90.81%**, PPL ratio 1.0311
(previous quality 0.106834; small 0.146756). This is an internal pre-gate
measurement on one local slice, not a replacement for the capability gates.

## 4. Artifacts

- Summary JSON/text: [`results/strong-gate-d3/summary-D3-strata.json`](../results/strong-gate-d3/summary-D3-strata.json),
  [`summary-D3-strata.txt`](../results/strong-gate-d3/summary-D3-strata.txt)
- Raw outputs: `results/strong-gate-d3/raw/`; cap reruns and coding audit:
  `results/strong-gate-d3/caps/`; PPL summaries: `results/strong-gate-d3/ppl/`;
  HS/WG task records: `results/strong-gate-d3/choice/`
- Scripts/configs: `scripts/strong-gate-d3/`, `results/strong-gate-d3/config-D3-*.json`
- Archived previous-quality gate/audit:
  [`strong-gate-previous-quality.md`](strong-gate-previous-quality.md) and
  `results/strong-gate/` (previous quality, kept as historical evidence).

## 5. Remaining measurement gaps

Teacher KL is measured on the 32-window slice for D3/previous quality/small;
full-corpus KL, repeated AIME/GPQA seeds, full MATH-500, full coding/tools
protocols, RULER/LongBench and long-form 1M generation on Strata remain open.
D3's 12 GB VRAM cache profile is not yet measured (the small point's 5376
cache profile remains the measured 12 GB configuration).
