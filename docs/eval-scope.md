# Evaluation scope: benchmarks for quantization damage

This is the proposed working scope for the gaps listed in
[`metrics.md`](metrics.md). The goal is not to collect the biggest leaderboard
scoreboard; it is to measure **quantization damage** relative to the BF16/FP8
reference with enough sensitivity and breadth that a recipe decision (codec,
allocation, shrink) is not made on PPL or a saturated multiple-choice screen
alone.

**Decisions locked (2026-12-23):**

- Use **both teachers**: official BF16 and the FP8 source, on the same frozen
  token slices. Report KL/NLL/top-1 against each and the FP8-vs-BF16 floor.
- Reasoning caps: **32K** for routine baseline, **64K** for finalist confirm;
  report capped fraction separately and run an **uncapped** (EOS/context-bound)
  demonstration on a fixed subset for finalists + BF16 reference.
- Run **all comparison arms eventually**: BF16/FP8 references, release
  small/quality, candidates, Unsloth, ISTA, Huawei MACaQ-R, plus matched top-k
  and table controls.

## 1. Principles

- **Continuous damage signal first.** Teacher-relative likelihood (KL,
  top-1 agreement, domain NLL) is cheap per arm and sensitive to small changes.
- **Generation tasks are the capability gate.** Likelihood/multiple-choice
  tasks stay as smoke tests; decisions use generation with execution/answer
  graders.
- **Compare to a reference, not to raw scores.** Report both absolute score and
  damage/recovery relative to BF16 (and FP8 where relevant): e.g. recovery =
  quantized task score / BF16 task score (ISTA style), or Δ NLL/KL.
- **Matched conditions.** Same active experts (top-k), same table precision
  (or deliberate table A/B), same engine, same effort/cap; calibration text
  disjoint from all eval text.
- **Enough samples and repeats.** Temp-1.0 generation needs multiple
  seeds/runs; report mean ± SE and cap/termination counts. Use paired
  comparisons only when the same items and seeds are run.
- **Funnel, not equal cost for every arm.** Fast distributional screen for all
  experiments; a compact generative gate for promoted candidates; full
  confirm for finalists only.

## 2. Core metric groups

### A. Teacher-relative distributional damage (non-negotiable, P0)

| metric | what it catches | protocol / cost |
|---|---|---|
| **KL divergence to BF16/FP8 teacher** (mean + p95) | overall distribution shift; direct quantization damage | dump teacher logits once (`llama-perplexity --save-all-logits`), run `--kl-divergence --kl-divergence-base`; report full llama.cpp stats (KLD, mean Δp, RMS Δp, top-p same). Cost per arm: minutes once logits exist. |
| **Top-1 agreement / NLL ratio by domain** | localized shifts hidden by mean PPL | held-out slices from web (C4/FineWeb), code (`corpora/code-eval.txt`), math/reasoning text, multilingual text, chat/tool/JSON format; compare NLL to teacher on the exact same tokens. |
| **WikiText-2 test + C4 PPL** | continuity and out-of-distribution check | keep WikiText-2 test for comparability; add C4 or equivalent OOD web corpus; calibration text must be disjoint from both. |

**Teacher/logit storage:** the engine's logit file stores every token's
full-vocabulary logits in 16-bit form; Qwen4 has 248,320 vocab entries, so one
token is ~0.5 MB. About 5,000-10,000 tokens is already 2.5-5 GB per slice.
Scope a fixed 5k-10k-token stratified slice per domain first (or add a
top-k/streaming KL mode later). Generating teacher logits is the one heavy
one-time step; it may need a larger GPU/pod or CPU streaming if the full
BF16+table model does not fit locally. Cache the logits as a versioned
artifact.

### B. Reasoning and knowledge (generation)

| benchmark | why | protocol / scope | status |
|---|---|---|---|
| **AIME 2025 + HMMT** (existing `qwen4-hard-v1` reasoning subset, plus full AIME25) | hard-math screen; catches reasoning/cap collapse | thinking `xhigh`, **no low cap** (or report capped vs uncapped), repeat 3-10 runs; report caps separately | local; current 16K `high` protocol is capped and low-effort |
| **MATH-500** | free-form multi-step math, less saturated than multiple choice; MACaQ uses it | 500 problems, answer grading; for screen use fixed 100-item stratified subset first; report pass@1 and caps | dataset not yet local; math text needed |
| **GPQA-Diamond** | hard science reasoning; less saturated than HS/WG/ARC; used by ISTA | 198 questions, 3 samples (ISTA style), thinking `xhigh`; report pass@1 | dataset/license access not local yet |
| **HellaSwag/WinoGrande** | cheap continuity/regression checks | keep frozen 1000-task logs; **do not treat as the gate** | local, already have paired baselines |

### C. Instruction following, tools and failure modes

| benchmark | why | protocol / scope | status |
|---|---|---|---|
| **IFEval** | instruction following/formatting under generation; MACaQ uses it with 10 seeds; catches degeneration HS/WG cannot see | 541 prompts; strict prompt-level + loose; run 3 seeds for screen, 10 for final if needed; report ±SE | local dataset cache exists from campaign; only small was run |
| **tools100 (`qwen4-hard-v1/tools.jsonl`)** | multi-turn tool-call accuracy, mock environment, ordered calls; directly tests agentic degradation | 100 items, deterministic grader, concurrency 1; report exact-match/errors/turns/caps | local frozen set; not yet run |
| **termination / repetition / structured-output smoke** | loops, EOS failure, invalid JSON, schema drift; Scion showed these can be first-order quantization damage | fixed prompt set (e.g. runtime prompts + chat template), greedy and temp 1.0, 8-32 prompts; report stop rate, cap rate, repetition metrics, JSON/schema pass | partially covered by runtime smoke; not a scored gate |

### D. Coding (execution-based)

| benchmark | why | protocol / scope | status |
|---|---|---|---|
| **`qwen4-hard-v1` coding100** (50 LiveCodeBench v6 + 50 CodeContests) | complete the planned confirm; language/algorithmic generation with execution tests | 100 items, test harness, timeout/caps, repeat if cheap | local frozen set; not yet run |
| **LiveCodeBench v6** | strong generation coding benchmark; ISTA reports n=3 | release_v6, pass@1, 3 samples for finalists; use coding100 as local screen first | dataset/cache partial; harness not yet installed |
| **HumanEval / MBPP** | continuity with 2026-12 campaign; HumanEval is nearly saturated, MBPP has more headroom | 164 / 500 (or 200 subset); run 3 seeds for finalists; do not rely on HumanEval alone | campaign ran small only; local outputs exist |
| **Terminal-Bench 2.1 / DeepSWE 1.1** | agentic coding; ISTA's strongest distinct evidence | 89 / 113 tasks, Docker/agent harness; **finalists only**, high setup cost | not installed; heavy; optional unless claiming agentic parity |

### E. Long context and vision

| benchmark | why | protocol / scope | status |
|---|---|---|---|
| **RULER** | multi-needle, multi-hop, aggregation/counting; measures long-context quality where NIAH is saturated | at 16K and 32K on the 12 GB profile first; expand to 64K/128K/256K only when memory allows; report per-task | not installed; NIAH only currently |
| **LongBench v2 / long summarization subset** | realistic long-document QA/summarization; checks retention/aggregation | fixed subset with answer/ROUGE grading; run finalists or a small slice | not installed |
| **Vision150** | multimodal capability; current D3 137/150 (Strata, 0 caps), small reference 143/150 cap-extended (Loom raw 131) | full 150 per candidate + matched F16 control on same engine/config; raise MMMU cap or report capped separately | local; D3 and small 150 done; Q8 full-set not run |
| **harder vision (e.g. MMMU-Pro) optional** | DocVQA/ChartQA are near ceiling | only if Vision150 is flat for candidate comparisons | not scoped yet |

## 3. Funnel and budgets

Exact times depend on the 20 GB card, concurrency and caps, but the tiers are:

| stage | gates | when | rough cost per arm |
|---|---|---|---|
| **0. Distribution** | KL + top-1 + 4-domain NLL (cached teacher logits) | every quantization/recipe experiment | minutes |
| **1. Fast capability screen** | HS/WG legacy smoke + AIME/HMMT (cap-reported, repeated if changed) + IFEval + tools100 (or first 50) + coding subset / MATH-100 | every candidate arm that changes codebook or allocation | ~2-5 h |
| **2. Candidate confirm** | full reasoning 100 uncapped/high-cap, MATH-500, GPQA-Diamond 3 samples, coding100 + HumanEval/MBPP, IFEval 3-10 seeds, full tools100, Vision150 candidate + F16 control | finalists only | ~1-3 days local |
| **3. Finalist extras** | LiveCodeBench v6 n=3, RULER 16K/32K, LongBench subset, Terminal-Bench/DeepSWE if agentic claim | release/competitive claim | days / external harness |

Keep HS/WG and WikiText-2 PPL in the report as **cheap continuity anchors**,
but do not promote/reject an arm on them alone. A candidate should not be
promoted if it shows a significant regression on any Tier-1 capability gate or
a large KL/domain-NLL move without a compensating explanation.

## 4. What is already local vs to fetch/build

| resource | state |
|---|---|
| `qwen4-hard-v1` reasoning/coding/tools 100 each; graders | **local/frozen** |
| Vision150 items + local images; vision150_eval.py | **local** |
| HS/WG frozen logs/corpora; WikiText-2 train/test; `code-eval.txt`; mixed corpus | **local** |
| IFEval, GSM8K, ARC, HumanEval, MBPP, LCB v6, AIME/HMMT | campaign datasets/harness used; outputs only for release small; environment not installed |
| GPQA-Diamond | not local; access terms/approval may be needed; small dataset |
| MATH-500 full set | only 25 MATH500-L5 items in local confirm100; full set to fetch |
| RULER / LongBench v2 | not local; fetch + runner needed |
| C4 or other held-out web OOD corpus | not local; fetch a fixed slice (or use held-out FineWeb-Edu) |
| BF16/FP8 teacher logits | not generated; one-time heavy step; disk 5-10 GB per slice |
| Docker/agent harness for Terminal-Bench/DeepSWE | not installed; optional finalist stage |

## 5. Suggested defaults to review

### 5.1 Teacher logit slices

- **Five domains** (all disjoint from calibration and from generation-eval
  answers where possible):
  1. **Web/OOD:** fixed 4,096-token slice from C4 validation or FineWeb-Edu
     (fixed shard/offset, recorded hash).
  2. **Code:** fixed 4,096-token slice of the existing local
     `work/corpora/code-eval.txt` (record hash; not used in calibration).
  3. **Math:** 4,096 tokens of GSM8K **train** question+solution text (not
     the test split and not `qwen4-hard-v1` items).
  4. **Multilingual:** 1,024 tokens each of four languages (e.g. German,
     French, Chinese, Spanish) from FLORES-200 or a frozen Wikipedia slice
     (4,096 tokens total).
  5. **Chat/tool/JSON:** 4,096 tokens built from `tools_demos.jsonl` reference
     calls and a few fixed JSON/schema transcripts, run through the Qwen model
     template. `tools_demos` is grader-only reference data, never sent as a
     model task.
- **Size:** 4,096 tokens per domain (8x512 chunks) = 20,480 tokens total. At
  Qwen4's 248k vocabulary and 16-bit logit storage that is ~9.7 GiB per
  teacher, ~19.4 GiB for BF16+FP8. Start with a 2,048-token/domain pilot
  (~9.7 GiB both) to measure variance, then expand if needed. Report mean and
  p95 KL/top-1/NLL, chunk-level bootstrap CI, and a token-level breakdown.
- **PPL continuity:** WikiText-2 test 200x512 (no teacher logits needed) and
  C4 PPL at 512 context for every arm; calibration text must not overlap.
- **Compute dependency:** the full BF16 (and probably FP8) teacher with the
  full PLE table will not fit the local 20 GB GPU / 30 GB RAM. The one-time
  teacher-logit generation needs a larger GPU/pod or a slow CPU-streaming
  pass; this is the main scheduling dependency. Remember `--save-all-logits`
  stores full-vocab logits, so use the fixed slices above and check disk.

### 5.2 Cap policy

- **Screen:** 32K completion cap, thinking `xhigh`, report capped fraction and
  "solved only after extension" separately.
- **Finalist confirm:** 64K cap, same reporting.
- **Uncapped demonstration:** BF16 reference + the finalist candidate on a
  fixed reasoning subset (suggest AIME/HMMT 30, or the 100-item reasoning set
  for the single winner) with no artificial completion cap (EOS or server
  context limit only); report context-cap hits separately. This tells us how
  much of a capped score is protocol-limited rather than quantization damage.

### 5.3 Suggested gate allocation

| stage | arms | benchmarks |
|---|---|---|
| **0. Distribution / smoke** | every experiment arm (cheap sweep questions) | KL/top-1 + domain NLL (cached logits), WikiText-2 test + C4 PPL, HS/WG smoke, termination/format smoke |
| **1. Candidate gate** | every arm that could plausibly ship (small-MTP-Q4K etc.; D3 is now quality) | Stage 0 + AIME/HMMT 30 at 32K `xhigh` (3 repeats) + IFEval 541 (1 seed) + tools100 + fixed 25-item coding subset + existing 25 MATH500-L5 items |
| **2. Finalist confirm** | release small/quality, promoted candidate, top competitor arms | Stage 0 + 100-item reasoning at 64K `xhigh` + MATH-500 (500, 32K or 64K) + GPQA-Diamond 198 x3 + IFEval 3 seeds + coding100 + HumanEval/MBPP + tools100 + Vision150 candidate + F16 control + RULER 16K/32K + uncapped demo on fixed subset |
| **3. Release/claim extras** | finalist + BF16/FP8 references if claiming external parity | LiveCodeBench v6 n=3, LongBench v2 subset, RULER 64K+ if hardware allows, Terminal-Bench 2.1 / DeepSWE 1.1 optional agentic |

- Keep HS/WG/PPL in every report as continuity anchors, not as the promotion
  decision.
- A 1-seed IFEval screen has ~1.7% SE on 541 prompts; use it only to catch
  large regressions, repeat for finalists.
- Do not compare our AIME screen against ISTA's AIME25 avg@10 until the
  protocol (full set, effort, cap, repeats) matches.

### 5.4 Arm order (all arms eventually)

1. **References / teacher logits:** BF16 full source, FP8 source; release small
   and release quality = D3 on the same protocols (BF16 generation can be too
   large locally; stream teacher logits/activations on the larger-GPU run).
2. **Candidates:** small-MTP-Q4K; D3 is promoted to quality (previous quality
   and quality-MTP-Q4K are superseded).
3. **External codebooks:** Unsloth UD-IQ2_XXS and UD-IQ2_S, ISTA
   GSQ-RCO IQ2_S and IQ3_XXS, Huawei MACaQ-R 2.75-bit.
4. **Matched controls:** scalar top-12 on Unsloth/ISTA files, BF16 table on
   ISTA bodies where feasible, Facet table/BF16 controls where relevant.
5. **Archived/rejected arms** (M2 MACaQ275, late3, PLE table variants) only if
   they are needed to reproduce a claim; otherwise record them as rejected.

### 5.5 Open check before first run

- Confirm exact local/remote machine that can run the BF16/FP8 teacher and
  generate logits.
- Confirm GPQA-Diamond access/licensing and the RULER/LongBench runners.
- Freeze hashes/offsets for the five teacher-relative slices and the 25-item
  coding subset.
- Decide whether MATH-500 confirm uses 32K or 64K cap first (cost estimate on
  one arm).
