# Evaluations

## Protocols

**Perplexity.** `llama-perplexity` on `corpora/wikitext2-train.txt`, `-c 512
-b 512 -ub 512`, 20 and 200 chunks. The table is loaded with `--ple`; the
expert count is the runtime override under test.

**HellaSwag.** `llama-perplexity --hellaswag --hellaswag-tasks 1000` on
`corpora/hellaswag_val_full.txt`, same context settings.

**WinoGrande.** `llama-perplexity --winogrande --winogrande-tasks 1000` on
`corpora/winogrande-debiased-eval.csv`, same context settings. On `qwen4exp`,
apply the eval-only no-share patch from `scripts/bench-2026-12/`; the stock
shared-prefix batch trips the PLE multi-sequence guard.

The PPL and HellaSwag corpora are the standard wikitext-2 train file and the
HellaSwag validation set; they are not redistributed here. The 30-item AIME
set and the grader are in `eval/`.

**AIME/HMMT screen.** The first 30 items of `eval/qwen4-hard-v1/reasoning.jsonl`
(25 AIME 2025 plus 5 HMMT 2024), 16k cap, thinking high, temperature 1.0,
top-p 0.95, top-k 20, three concurrent slots. The frozen set and the math
grader are in `eval/`.

```bash
python scripts/qwen4-hard-eval.py \
  --url http://127.0.0.1:1242/v1/chat/completions \
  --family reasoning --max-tokens 16384 --concurrency 3 \
  --temperature 1.0 --effort high --thinking on --limit 30 \
  --out results/aime30-small-top12.jsonl
```

**Confirm.** 100 reasoning + 100 coding + 100 tools, 32k completion cap, same
sampler. The coding set is `coding.jsonl.gz`; the harness handles it. The
tools harness sends the item's schemas, executes each call in a fresh mock
environment, and loops up to 8 turns before grading the ordered calls. This is
a post-release follow-up and is not run yet.

```bash
# on a 32k-capable server
python scripts/qwen4-hard-eval.py --family reasoning --max-tokens 32768 \
  --concurrency 3 --temperature 1.0 --effort high --thinking on \
  --out results/confirm-reasoning.jsonl
python scripts/qwen4-hard-eval.py --family coding --max-tokens 32768 \
  --concurrency 1 --temperature 1.0 --effort high --thinking on \
  --out results/confirm-coding.jsonl
python scripts/qwen4-hard-eval.py --family tools --max-tokens 16384 \
  --concurrency 1 --temperature 1.0 --effort high --thinking on \
  --out results/confirm-tools.jsonl
```

**MTP.** Fixed 36-token compiler prompt, 512 completion tokens, greedy,
`--spec-type draft-mtp --spec-draft-n-max N`. Acceptance is read from the
server log (`draft acceptance = ...`). Use `scripts/spec_bench.sh`; set `BIN`
and `TABLE` explicitly.

**Vision150.** The frozen `vision150` set (50 DocVQA, 50 ChartQA, 50 MMMU),
one image per request, `llama-server --mmproj`, temperature 0, thinking high,
1024 completion tokens. The frozen manifest caps MMMU at 64; this model
reasons before the option letter, so the release run raises MMMU to 1024 and
records the deviation. DocVQA uses ANLS >= 0.5; ChartQA uses 5% numeric
relaxation or normalized exact; MMMU uses the option letter.

```bash
python scripts/vision150_eval.py \
  --items eval/vision150/items.jsonl \
  --images /path/to/vision150 \
  --out results/vision150-small-top12.jsonl --max-tokens 1024
```

The server command:

```bash
./build-hip/bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  -c 8192 -np 1 -ngl 99 -fa on --jinja --image-min-tokens 1024
```

### 2026-12 campaign

The campaign reran the small point at top-12 on Loom v1.0.1 and added context,
retrieval, and serving measurements. Full tables and failure modes are in
[`benchmark-2026-12.md`](benchmark-2026-12.md); raw cells are in
`results/2026-12/`.

| task | protocol | n | score |
| :--- | :--- | ---: | ---: |
| PPL 200x512 | f16 KV | 200 | 8.6627 |
| HellaSwag | raw loglikelihood | 1000 | 80.3% |
| WinoGrande | raw loglikelihood | 1000 | 74.3% |
| ARC-Challenge / Easy | 0-shot chat, letter answer | 1172 / 2376 | 95.05% / 96.97% |
| GSM8K | 5-shot chat, thinking high | 400 | 93.25% |
| IFEval | 0-shot chat, thinking off | 541 | 79.3% strict |
| HumanEval | 0-shot chat, body-only prompt | 164 | 75.61% pass@1 |
| MBPP | 3-shot chat, thinking off | 200 | 50.5% pass@1 |
| AIME-30 | thinking high, temp 1.0 | 30 | 15/30 at 16k; 19/30 with 32k extension |

ARC uses a generative protocol because raw loglikelihood scored near chance on
this chat model. HumanEval uses a body-only prompt and a filter that repairs
the first-line indentation lost by the chat template; the stock prompt scored
0 because the model repeated the signature and the `\ndef` stop sequence cut
it. GSM8K and MBPP are subsets (400/1319 and 200/500); the full sets are open.

Context-fit, NIAH, and serving protocols and results are in the campaign
report. In short: one card reaches 256k f16 / 512k q8_0, and 1M q4_0 with
`-b 128 -ub 32`; two cards reach 1M f16/q8_0. Single- and 3-needle NIAH pass
at 1M.

## Results

| model | experts | PPL 200x512 | HS1000 | AIME-30 | MTP n=2 |
|---|---|---:|---:|---:|---:|
| quality, IQ2_S/IQ3_XXS | top-8 | 8.9543 | 79.7% | 19/30 | 0.686 |
| quality, IQ2_S/IQ3_XXS | top-12 | **8.4371** | **81.3%** | 19/30 | **0.652** |
| quality, IQ2_S/IQ3_XXS | top-16 | 8.4393 | - | - | - |
| quality, per-layer 8/16 | 8/16 | 8.3840 | - | - | - |
| small, IQ2_XS/IQ2_S | top-8 | 9.3012 | - | 14/30 | 0.575 |
| small, IQ2_XS/IQ2_S | top-12 | 8.6939 | 80.7% | **20/30** | 0.628 |
| small, per-layer 8/16 | 8/16 | **8.5844** | - | 18/30 | **0.674** |

The small body is much more sensitive to the expert count than the quality
body (14/30 at top-8 vs 20/30 at top-12). The per-layer 8/16 schedule buys PPL
and MTP acceptance at the same average expert count, but loses AIME items
(18/30), so it is an efficiency option, not the default.

### Vision150

| model | subset | correct | n | accuracy |
|---|---|---|---:|---:|
| small, top-12 | DocVQA | 50 | 50 | 100% |
| small, top-12 | ChartQA | 48 | 50 | 96% |
| small, top-12 | MMMU | 33 | 50 | 66% |
| small, top-12 | **all** | **131** | **150** | **87.3%** |

The MMMU run used a 1024-token answer budget; 15/50 MMMU items hit the cap and
are counted as misses. Raise the cap for longer reasoning. DocVQA and ChartQA
finished within 1024.

## Evidence

- `results/aime30-quality-top12.jsonl` - 19/30.
- `results/aime30-quality-top8.jsonl` - 19/30.
- `results/aime30-small-top12.jsonl` - 20/30.
- `results/aime30-small-top8.jsonl` - 14/30.
- `results/aime30-small-k8-16.jsonl` - 18/30.
- `results/wikitext-200x512.log` - quality top-8 PPL 8.9543.
- `results/wikitext-20x512.log` - quality top-8 PPL 9.2745 (20 chunks).
- `results/ppl-quality-top12.log` - quality PPL 8.4371.
- `results/ppl-small-top12.log` - small PPL 8.6939.
- `results/hellaswag1000.log` - quality top-8 HS 79.7%.
- `results/hs-quality-top12.log` - quality HS 81.3%.
- `results/hs-small-top12.log` - small HS 80.7%.
- `results/mtp-compiler-n2.log` - quality top-8 MTP 0.686.
- `results/mtp-compiler-n2-top12.log` - quality top-12 MTP 0.652.
- `results/mtp-compiler-n3.log` - quality top-8 MTP n=3 0.580.
- `results/mtp-small-q8-top8.log` - small Q8 0.575.
- `results/mtp-small-q8-top12.log` - small Q8 0.628.
- `results/mtp-small-q8-k8-16.log` - small Q8 per-layer 0.674.
- `results/mtp-small-f16-top8.log` - small F16 0.543.
- `results/mtp-small-nospec.log` - no-spec baseline 63.6 t/s.
- `results/vision150-small-top12.jsonl` - 131/150 (DocVQA 50/50, ChartQA 48/50, MMMU 33/50).
- `results/vision150-small-top12.summary.json` - aggregated vision150 result.
- 32k smoke: `reasoning:aime2025:1`, 10,590 completion tokens, 192 s, correct
  (small point, local 20 GB GPU). The full 300-item confirm is still pending.

## Evidence scope

- The 30-item screen is directional. It is not the full 300-item/32k confirm
  set. A one-item difference is noise. The full confirm is a post-release
  follow-up, not a flip gate.
- AIME runs use temperature 1.0 and no fixed seed; repeat runs move by about
  one item.
- Quality MTP is 0.652 at the baked top-12 and 0.686 at the top-8 override.
- The small MTP numbers are Q8. The F16 head was slightly worse on the small
  body (0.543 at top-8) and is not shipped there.
- Vision150 uses the full F16 mmproj. The frozen manifest caps MMMU at 64;
  the release run uses 1024 because this model reasons before the letter.
  Images are not redistributed; see `eval/README.md` for sources and hashes.
