# Evaluation sets

The sets are frozen. Do not edit an item, a grader, or an image after a run; a
change is a new protocol version.

## `qwen4-hard-v1`

| file | n | purpose |
|---|---:|---|
| `reasoning.jsonl` | 100 | AIME 2025, HMMT 2024/2025, MATH-500 level 5 |
| `coding.jsonl.gz` | 100 | LCB v6 stdin + Codeforces 1800-2400 |
| `tools.jsonl` | 100 | calendar/files/api/approval/tabular, 20 each |
| `tools_demos.jsonl` | 100 | grader-only reference calls; never send to a model |

The first 30 reasoning items (25 AIME 2025 + 5 HMMT 2024) are the AIME-30
screen used in the release table. The full 100 reasoning + 100 coding + 100
tools is the 300-item/32k confirm protocol; the confirm run is a post-release
follow-up and has not been run.

Protocol: 32k completion cap, thinking high, temperature 1.0, top-p 0.95,
top-k 20, three concurrent slots for the screen; grade with
`graders/grade_math.py`. Coding runs each item's frozen stdin/stdout tests
with a per-item timeout (`graders/run_code.py`). Tools send the item's schemas,
execute each call in a fresh mock environment, and loop up to 8 turns before
replaying the ordered calls (`graders/grade_tools.py` + `graders/tool_envs.py`).

## `vision150`

150 items: 50 DocVQA, 50 ChartQA, 50 MMMU. `items.jsonl` has the frozen
prompts, answers, image paths, and per-item caps; `manifest.json` has the set
and image hashes.

The benchmark images are **not redistributed** here. Rebuild them from the
sources listed in `manifest.json` with the `build_vision.py` script from the
Scion eval tree, then verify `images_sha256`. The release run used the local
frozen copy at `qwen 4/eval/vision150`.

Protocol: one image per request, `llama-server --mmproj`, temperature 0,
thinking high, 1024 completion tokens. The frozen manifest caps MMMU at 64;
the release run raises MMMU to 1024 because this model reasons before the
option letter, and records the deviation. DocVQA is ANLS >= 0.5; ChartQA is
5% numeric relaxation or normalized exact; MMMU is the option letter.

```bash
python scripts/vision150_eval.py \
  --items eval/vision150/items.jsonl \
  --images /path/to/vision150 \
  --out results/vision150-small-top12.jsonl --max-tokens 1024
```

Release run (small point, top-12): **131/150** - DocVQA 50/50, ChartQA 48/50,
MMMU 33/50. 15/50 MMMU items hit the 1024-token cap and are counted as misses.

## Graders

- `graders/grade_math.py` - math answer extraction and comparison.
- `graders/grade_vision.py` - DocVQA/ChartQA/MMMU as above.
- `graders/run_code.py` - coding item runner.
- `graders/grade_tools.py` + `graders/tool_envs.py` - tool replay grader.

The graders are stdlib-only except `grade_math.py`, which uses `math-verify`,
`antlr4-python3-runtime==4.11`, and `sympy` (see `requirements.txt`).
