# 2026-12 benchmark drivers

These are the drivers used for the campaign recorded in
[`docs/benchmark-2026-12.md`](../../docs/benchmark-2026-12.md). They are
published as run, with the rig paths from the campaign; edit `WORK`, `ENG`,
`MODEL`, and `TABLE` before using them on another machine.

- `sweep.py` — context-fit cells (load, prefill, decode, VRAM).
- `niah.py` — single-needle NIAH.
- `niah_multi.py` — three-needle NIAH.
- `serving.py` — concurrency/TTFT probe.
- `perplexity-ple-noshare.patch` — eval-only patch for
  `tools/perplexity/perplexity.cpp` at tag `loom-v1.0.1`. It duplicates the
  common prefix per choice for `qwen4exp`, because the PLE graph rejects
  shared-prefix tokens. Apply it only to a benchmark build; the release
  `llama-server` binary is unchanged.

The raw CSVs and aggregated lm-eval results are in `results/2026-12/`.
