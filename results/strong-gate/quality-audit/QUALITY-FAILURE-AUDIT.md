# Quality quant — failure/cap audit (2026-12-25, final)

> **Archived (2026-12-29):** this evidence covers the **previous quality**
> body (`quality-IQ2_S-IQ3_XXS.gguf`), superseded by D3. Current D3 strong-gate
> evidence is in [`../../strong-gate-d3/`](../../strong-gate-d3/), with protocol
> and results in [`../../../docs/strong-gate.md`](../../../docs/strong-gate.md)
> and the archived comparison in
> [`../../../docs/strong-gate-previous-quality.md`](../../../docs/strong-gate-previous-quality.md).

Scope: released `quality` body (`IQ2_S` gate/up, `IQ3_XXS` routed down) in
the strong gate (`strong-gate/results/quality/*.jsonl`): all **312 stored
failures/caps** across the eight scored tasks. Raw frozen files are untouched.
Audit artifacts: `strong-gate/results/quality-audit/`; diagnostic reruns:
`strong-gate/results/quality-caps/`.

## 1. Headline

Most stored quality “failures” were **evaluation-harness effects, not
quantization damage**:

- `math_verify 0.9.0` refuses to parse in worker threads and the grader
  silently falls back to exact string equality. Sequential re-grade raises
  quality **MATH-500-100 65 → 92** and **reasoning100-64K 63 → 80**; a further
  7 + 5 answers are correct in the text but missed by the extractor, giving
  **99/100** and **85/100**. With cap reruns: **MATH 100/100 effective** and
  **reasoning100 88/100 effective**. All arms were under-counted; the old
  “quality +11 MATH (p=.013)” was an artifact (corrected +3, p=.58).
- Tools100 strict score 59 is mostly grader policy: **17** failures are
  tabular tasks whose final state is correct after rejecting invalid `where_op`
  guesses (the tool schema leaves ops unenumerated); **20** are files tasks
  differing only in whether the manifest lists `manifest.txt` itself. Only
  **4** are genuine API-state errors → **76/100 state-correct**.
- Coding25's `run_code.py` only runs Python and its fence regex is confused by
  `cpp`/multiple fences/prose. Four valid C++/Python solutions were rejected;
  non-cap coding is **9/25** diagnostic (not 5). Cap continuation solved 1 more
  → **10/25** diagnostic.
- Vision150: all 14 misses were MMMU items cut at 1024 tokens; 4096-token
  reruns solved **10/14** → **142/150**.
- IFEval: 18 strict failures hit the 1024-token cap; 4096-token reruns solved
  **11/18** → strict **446/541 = 82.44%** (from 80.41%), loose **465/541 =
  85.95%**.
- **Cap extensions (+32K continuation from the exact truncated prefix, except
  vision/IFEval fresh reruns) solved 37 of 90 stored caps**: AIME 2/6, MATH
  1/1, GPQA 9/28 (27 attempted; 1 loop not run), reasoning100 3/10, coding 1/13
  (12 attempted), Vision 10/14, IFEval 11/18. Another 39 caps remained capped
  at the extended budget; 5 ended wrong; 2 were skipped loops; 7 IFEval failed
  for instruction reasons after the cap was lifted.

**Bit-spend conclusion:** no precision-limited failure cluster is present.
Quality leads PPL on all four domains and is at least tied on corrected
free-form gates; residual errors are isolated reasoning slips, hard GPQA items,
instruction-following misses, or long-tail non-termination. Do not add expert
bits based on the old failure list. Fix the harness/grading and budget first.

## 2. Corrected cross-arm scores (frozen assets, sequential re-grade)

| task (protocol) | small | quality | caps small / quality |
|---|---:|---:|---:|
| AIME-30 32K xhigh | 20/30 | 21/30 | 4 / 6 |
| MATH-500-100 32K xhigh | 89/100 | 92/100 | 0 / 1 |
| GPQA-Diamond 32K xhigh | 152/198 | 152/198 | 29 / 28 |
| reasoning100 64K xhigh | 74/100 | 80/100 | 14 / 10 |

Stored values were AIME 20/21, MATH 54/65, GPQA 152/152, reasoning 57/63.
Corrected paired deltas:

| comparison | AIME | MATH100 | GPQA | reasoning100 |
|---|---:|---:|---:|---:|
| quality vs small | +1 (p=1.0) | +3 (p=.58) | 0 (p=1.0) | +6 (p=.26) |

Quality PPL remains best on all four domains: WikiText-2 test **7.4728** vs
7.6044 small; C4 **12.7687** vs 13.0761; GSM8K-train **1.6153** vs 1.7187;
code-eval **1.6229** vs 1.6309.

**Quality only, diagnostic cap extensions (not matched across arms):**
AIME **23/30** (4 caps), MATH **100/100 effective**, GPQA **161/198 = 81.31%**
(17 caps, 20 wrong), reasoning100 **88/100 effective** (7 caps, 5 wrong),
coding **10/25** language-aware (11 caps, 4 wrong), Vision **142/150**, IFEval
strict **82.44%** / loose **85.95%**, tools **76/100 state-correct**.

## 3. Decomposition of quality stored failures/caps

| task | n | stored correct | corrected seq | extractor salvage | cap rerun solved | effective correct | remaining caps | genuine non-cap wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AIME-30 32K | 30 | 21 | 21 | 0 | 2 | **23** | 4 | 3 |
| MATH-500-100 32K | 100 | 65 | 92 | 7 | 1 | **100** | 0 | 0 |
| GPQA-Diamond 32K | 198 | 152 | 152 | 0 | 9 | **161** | 17 | 20 |
| reasoning100 64K | 100 | 63 | 80 | 5 | 3 | **88** | 7 | 5 |
| coding25 32K | 25 | 5 | 5 (frozen) | 4 language-harness | 1 | **10** diagnostic | 11 | 4 |
| tools100 16K | 100 | 59 | 59 (strict) | 17 invalid-call/state-correct | 0 | **76** state-correct | 0 | 4 API + 20 manifest ambiguity |
| Vision150 F16 | 150 | 132 | 132 | 0 | 10 | **142** | 2 | 6 |
| IFEval strict | 541 | 435 | n/a | 0 | 11 | **446 strict / 465 loose** | 0 | 76 loose + 19 strict-only |

Notes: “corrected seq” is frozen `grade_math` run on the main thread on the
same text. “Salvage” = correct answer present in prose but missed by the
extractor (manually verified). “Genuine non-cap wrong” for GPQA includes the 2
cap items that ended stop and wrong after continuation; for coding includes one
cap-rerun wrong. Tools “manifest ambiguity” remains 20 under frozen state
grading.

### 3.1 The math-verify thread bug

`math-verify 0.9.0` raises `ValueError: Math-Verify 'parse' function doesn't
support threaded environment due to usage of signal.alarm() in timeout
mechanism...` inside `ThreadPoolExecutor`. `grade_math.grade_answer` catches
any exception and returns `gold == pred`. The harness graded in threads
(concurrency 3 MATH/AIME/GPQA, 2 reasoning100), so every symbolic answer not
byte-identical to gold was marked wrong.

Correct examples marked wrong: `\\dfrac{9a+11}{20}` vs `\\frac{11+9a}{20}`,
`x = 66` vs `66`, `[-2,\\,7]` vs `x \\in [-2,7]`, `11\\sqrt{2}` vs `11\\sqrt2`,
`-\\sqrt3` vs `-\\sqrt{3}`, `(8,\\,-2)` vs `(8,-2)`, `\\boxed{N=6}`, etc.
Sequential regrade fixes 27 MATH and 17 reasoning items for quality; the
harness must grade on the main thread (or use a thread-safe comparator).

### 3.2 Extractor salvage (12 quality items)

MATH-500-100 (7): algebra/109 (no box; prose `b=0`), intermediate_algebra/860
(`ellipse` in prose, trailing parenthetical extracted), prealgebra/1233 (10% in
prose, trailing check extracted), prealgebra/1784 (`**326.5**` markdown),
prealgebra/1973 (4 in prose, trailing check extracted), precalculus/452
(`(E)**` markdown), precalculus/695 (`y≤0, i.e. y∈(-∞,0]` compound box).
reasoning100 (5): hmmt2024:9 (set form), hmmt2024:27 (prose perimeter
`8√11`), hmmt2025:24 (final `2r²=20` after earlier box), hmmt2025:18 (final
`E=2025/101` after intermediate box), hmmt2025:9 (final `r=1037` after
intermediate box).

### 3.3 Genuine non-cap errors (after all fixes, before counting caps)

- **AIME-30 (3):** `aime2025:6` event/last-word miscount (271 vs 821);
  `hmmt2024:19` assumed f=g=h involution, missed non-equal triples (26 vs
  146); `hmmt2024:15` counted connected Q3 only, missed K4∪K4 (840 vs 875).
- **MATH-500-100 (0):** all 34 stored non-cap wrongs were thread/extractor
  artifacts; the only miss was the `geometry/880` cap, solved on continuation.
- **reasoning100 (5):** `aime2025:23` 150 vs 149; `hmmt2024:17` 22/5 vs 32/7;
  `hmmt2025:26` 757√15/80 vs 9√15; `math500:algebra/297` sign error in
  `(5√5−1)(−5√5−1)` computed −24 instead of −124 (336 vs 1736);
  `math500:geometry/880` 2√106 vs 2√113.
- **GPQA (18 original + 2 cap-rerun):** domain counts of the 18 original
  non-cap wrongs: Chemistry 9, Biology 5, Physics 4; all coherent option
  choices (e.g. gpqa10 B vs D, gpqa21 B vs C, gpqa30 A vs B). After
  continuation two capped items ended stopped and wrong: gpqa76 C vs D,
  gpqa118 A vs C.
- **Coding25 (3 non-cap + 1 cap-rerun):** `cf1615D` C++ passes 13/30 (tie
  output 0 vs 1); `lcb abc392_d` first C++ fence blank, second overcounts
  (`1.666…` vs `0.666…`); `cf1619F` Python formatting/blank lines mismatch;
  cap-rerun `cf1599H` emitted C++ that fails tests. In contrast, four
  non-cap items are harness false negatives (below) and cap `cf1575L` passes
  C++ on continuation.
- **Tools100 (4):** api41 summary 0 vs 20; api51 100 vs 180; api54 20 vs 40;
  api59 left qa record and omitted summary18.
- **Vision150 (6):** ChartQA 2 (`8` vs `0.08`; one combined-average question
  answered with components `31 and 55.88` where expected `43.44`), MMMU 4
  (two original non-cap + Accounting_5 A vs B and Music_30 B vs A after 4096).
- **IFEval (76 loose fails):** remaining uncapped/capped-failed constraints:
  letter frequency, forbidden words, length, capitalization, quotes,
  punctuation, repeating prompt, etc. (categories in
  `ifeval-quality-failures-v2.jsonl`).

## 4. Cap audit and cap re-runs

Stored quality caps: **90** (AIME 6, MATH 1, GPQA 28, reasoning 10, coding 13,
Vision 14, IFEval 18). Classification at original cap:

| task | cap | coherent | meander | loop | notes |
|---|---:|---:|---:|---:|---|
| AIME-30 32K | 6 | 6 | 0 | 0 | mid-derivation |
| MATH100 32K | 1 | 1 | 0 | 0 | geometry/880 net |
| GPQA 32K | 28 | 25 | 1 (79) | 1 (147) | 78 had derived D in reasoning; 147 repeats Hg/Sb fluorides |
| reasoning100 64K | 10 | 9 | 1 (hmmt2025:14) | 0 | long arithmetic/checking; hmmt2025:20 capped after boxed value |
| coding25 32K | 13 | 12 | 0 | 1 (1604) | 12 emitted no code before cap |
| Vision150 1024 | 14 | 14 | 0 | 0 | all MMMU, empty content |
| IFEval 1024 | 18 | 18 | 0 | 0 | 1023–1024 token responses, mid-sentence |

### 4.1 Continuation method

For reasoning/GPQA/AIME/MATH/coding caps we resumed the **same trajectory**
from the exact truncated reasoning prefix with llama.cpp
`continue_final_message` (`add_generation_prompt:false`), +32K tokens, same
temperature/effort/top-k. This is a diagnostic cap extension, not a fresh
sample. Test verified: continuation appends coherently and preserves the
prefix. Total budgets: AIME/MATH/GPQA/coding 64K, reasoning100 96K. Vision and
IFEval cap reruns were fresh requests at 4096 tokens.

### 4.2 Results (37/90 caps solved)

| task | attempted | solved | still capped | cap→wrong | skipped loop | notes |
|---|---:|---:|---:|---:|---:|---|
| AIME-30 | 6 | **2** (aime2025:13→60, :29→240) | 4 | 0 | 0 | 4 still cap at 64K |
| MATH100 | 1 | **1** (geometry/880→`2√113 feet`; unit text needs extraction audit) | 0 | 0 | 0 | effective 100/100 |
| GPQA | 27 | **9** (75,78,93,97,110,120,139,162,180) | 16 | 2 (76,118) | 1 (147) | 9/27 recover with +32K |
| reasoning100 | 10 | **3** (hmmt2024:20→184320, hmmt2024:10→693, hmmt2025:20→448/3) | 7 | 0 | 0 | 7 still cap at 96K |
| coding25 | 12 | **1** (cf1575L C++ passes all tests) | 10 | 1 (cf1599H) | 1 (1604) | 10 still no final code at 64K |
| Vision150 (4096) | 14 | **10** | 2 (Math_13, Marketing_12) | 2 (Accounting_5, Music_30) | 0 | MMMU 34→44/50 |
| IFEval (4096) | 18 | **11 strict pass** | 0 | 7 instruction fail (6 loose, 1 strict-only) | 0 | all finished <4096 tok |

Still-capped items after extension show two patterns:
- GPQA: some degenerate `Hmm` loops (gpqa8, gpqa69 strongly; rep8 0.20/0.55),
  others long but coherent/unresolved; 16 left capped at total 64K.
- Reasoning100: 7 left capped at 96K; 3 show heavy meander (hmmt2024:28,
  hmmt2024:30, hmmt2025:14), 4 coherent but unfinished long derivations.
- Coding: 10 left capped without final code block (some mid-code-fragment).
- These are budget/termination capability failures; not evidence of a
  particular low-bit tensor.

## 5. Harness bug details to fix

1. **Free-form math grading:** grade sequentially/main-thread; never call
   `math_verify.parse` in a ThreadPoolExecutor worker. Also normalize common
   unit/markdown wrappers or extract final boxed expression without units.
   Affected outputs: all concurrent reasoning-family strong-gate files and
   earlier confirm100 runs.
2. **Coding grader:** `run_code.py` regex
   `r"```(?:python|py)?\s*\n(.*?)```"` with `\s*` matches closing fences and
   captures prose between fences when a `cpp` fence or multiple fences exist;
   it also only executes Python while item prompts do not require Python.
   Fix extraction to anchor opening info strings line-wise and either require
   Python in the prompt or compile C++ in the grader. Diagnostic recovery:
   quality coding 5→9 non-cap.
3. **Tools:** enumerate valid `where_op` values in tool schema/description
   (`= != < <= > >=`); do not fail a trajectory on a recoverable error if the
   final state matches (or explicitly state no-error requirement). Fix the
   files prompt/manifest expectation: state whether `manifest.txt` lists
   itself; currently 20/20 files tasks fail only on that. State-only quality
   tools = 76/100 vs strict 59.
4. **Extraction:** math extractor should take the last boxed **answer** and
   strip trailing markdown/units; current last-line fallback picks check
   sentences. Seven MATH + five reasoning correct answers were missed.
5. **Caps:** Vision/IFEval 1024 tokens penalized coherent long responses (14
   Vision, 18 IFEval). Raise default/record cap or continue; report cap counts
   alongside scores.

## 6. Bit-spend analysis

- GGUF granularity is per tensor (`blk.N.ffn_{gate,up,down}_exps`), packing all
  128 routed experts; there is no per-expert type switch in the recipe without
  splitting tensors/loader changes. Practical levers are layer/projection
  groups. Shared expert (Q8_0) and router (F16) are already high precision.
- Matched-byte allocation sweep (12.695 GB research bodies) already showed
  early-20 quality is the weakest spend (PPL 8.6521, HS 80.5/WG 73.3);
  tail-20-quality reaches 8.4998, 81.3/73.9; down-heavy 8.5726, 81.6/74.9;
  full quality 8.4072, 82.0/75.4. Extra bits belong in tail/down if anywhere.
- Per-tensor sizes: IQ2_S 82 MiB, IQ3_XXS 98 MiB for each expert tensor.
  Upgrading gate/up IQ2_S→IQ3_XXS costs ~0.34 GB for 10 layers, ~0.67 GB for
  20 layers, ~1.34 GB for all 40 (before MTP/table); buildable from the F16
  body if a targeted experiment is later justified.
- Corrected evidence does not justify it now: quality is the PPL leader and
  has no systematic precision failure; residual misses are reasoning slips,
  hard GPQA/instruction-following errors, and caps/overthinking. Fix grader +
  decide whether to adopt longer budget / lower effort / better prompts before
  spending expert bits. If a bit experiment is still wanted, the only rational
  next arm is e.g. `quality + tail-20 gate/up IQ3_XXS` (~+0.67 GB), evaluated
  on a corrected cap-inclusive gate.

## 7. Artifacts

- `results/quality-audit/regraded-summary.json` — corrected scores + paired stats all arms.
- `results/quality-audit/quality-failure-audit-v3.jsonl` — per-item reasoning/math/GPQA failures + rerun outcomes.
- `results/quality-audit/coding-quality-failures-v2.jsonl`,
  `coding25-language-aware.jsonl` — coding audit + language-aware diagnostic.
- `results/quality-audit/tools-quality-failures.jsonl` — 41 tools failures categorized.
- `results/quality-audit/ifeval-quality-items.json`,
  `ifeval-quality-failures-v2.jsonl` — IFEval token counts/categories + rerun.
- `results/quality-audit/vision-quality-failures.jsonl` — vision baseline + 4096 rerun outcomes.
- `results/quality-caps/` — all cap rerun raw JSONL + `rerun-summary.json`.
- `strong-gate/analyze_reruns.py`, `rerun_continue.py`, `rerun_hard_eval.py`,
  `build_quality_audit.py`, `build_extended_quality_audit.py`,
  `audit_coding_quality.py`, `rerun_caps_common.sh`, `run_remaining_caps.sh`.
