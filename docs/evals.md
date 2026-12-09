# Evaluations

## Protocols

**Perplexity.** `llama-perplexity` on `corpora/wikitext2-train.txt`, `-c 512
-b 512 -ub 512`, 20 and 200 chunks. The table is loaded with `--ple`; the
expert count is the runtime override under test.

**HellaSwag.** `llama-perplexity --hellaswag --hellaswag-tasks 1000` on
`corpora/hellaswag_val_full.txt`, same context settings.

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

**MTP.** Fixed 36-token compiler prompt, 512 completion tokens, greedy,
`--spec-type draft-mtp --spec-draft-n-max N`. Acceptance is read from the
server log (`draft acceptance = ...`). Use `scripts/spec_bench.sh`; set `BIN`
and `TABLE` if the build/table are not in the development tree.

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

## Caveats

- The 30-item screen is directional. It is not the full 300-item/32k confirm
  set. A one-item difference is noise.
- AIME runs use temperature 1.0 and no fixed seed; repeat runs move by about
  one item.
- Quality MTP is 0.652 at the baked top-12 and 0.686 at the top-8 override.
- The small MTP numbers are Q8. The F16 head was slightly worse on the small
  body (0.543 at top-8) and is not shipped there.
