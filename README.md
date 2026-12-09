# Facet

Facet is the standard IQ-quantization side of the Scion/Facet work. It asks the
same questions as Scion - how small can a Qwen4 MoE package be, which experts
matter, what does the whole package cost - but answers them with imatrix IQ
quantization rather than ternary experts and trained corrections.

The recipe is an importance-aware IQ2/IQ3 expert mix, a Q6_K body, the full PLE
n-gram table as a separate host shard, the official MTP head, and the full F16
vision projector. The active-expert count is chosen on hard-task accuracy, not
only PPL. Both points share the table and projector.

Scion is the separate ternary family; it targets the smallest and most
intelligent result. Facet is the more traditional IQ path to the same questions,
and the package recorded here.

## Families

| family | approach | aim |
|---|---|---|
| **Scion** | ternary experts plus trained corrections | smallest and most intelligent |
| **Facet** | importance-aware IQ2/IQ3 experts, Q6_K body, non-ternary | conventional IQ, same questions |

Scion lives in a [separate repository](https://github.com/sky-is-green/scion);
a ternary result is not a Facet package.

## Packages

| package | base | body (small / quality) | table | PPL 200x512 | HS1000 | AIME-30 | MTP n=2 (top-12) |
|---|---|---:|---:|---:|---:|---:|---:|
| [Qwen4-35B-A4B](releases/qwen4-35b-a4b.md) | Qwen4-35B-A3B | 12.85 / 15.00 GB | 10.56 GB | 8.6939 / 8.4371 | 80.7 / 81.3% | 20/30 / 19/30 | 0.628 / 0.652 |

Vision150: **131/150** (DocVQA 50/50, ChartQA 48/50, MMMU 33/50) on the small
point with the F16 mmproj. The CUDA engine build is validated on an RTX 4090
(16k text + MTP).

The first package is the small/quality pair for Qwen4-35B-A3B. Both points share
one table and one F16 vision projector (0.90 GB). The release default is 12
experts/token (A4B), baked into the GGUF metadata; top-8 is a runtime override
for the A3B speed point (quality MTP is 0.686 at top-8).

This repository records the recipe, evaluation sets, and raw benchmark evidence
for both points.

## What Facet measures

- **Total package, not body only.** The 10.56 GB table and the 0.90 GB vision
  projector are part of the package; the table stays on host/SSD.
- **Hard tasks, not only PPL.** The 30-item AIME/HMMT screen is the directional
  check; the full 300-item/32k confirm set is a post-release follow-up.
- **Importance-aware IQ quantization.** The IQ2/IQ3 mix is chosen per tensor
  group, with the full table, the F16 vision tower, and the F16/Q8 MTP head.
- **Active experts are measured.** Top-8, top-12, top-16, and a per-layer 8/16
  schedule were all run; 12 is the default, 8/16 is an efficiency option.
- **Vision is included.** The full 27-block F16 projector is a separate shard;
  the text body stays quantized.
- **Every number has a log.** The HF card holds the specs and benchmarks; this
  repo holds the method, scripts, raw JSONL, and logs.

## Reproduce

- [`docs/method.md`](docs/method.md) is the exact export, imatrix, PLE, MTP,
  vision, and active-expert recipe.
- [`recipes/`](recipes) holds the tensor-type maps for both points.
- [`eval/`](eval) and [`docs/evals.md`](docs/evals.md) hold the frozen sets and
  protocols.
- [`results/`](results) holds the raw JSONL and benchmark logs.

## Repository layout

- `releases/` - package-specific pages (starting with Qwen4-35B-A4B).
- `docs/method.md` - the export, imatrix, tensor maps, PLE, MTP, vision, and top-k recipe.
- `docs/engine.md` - the runtime fork, the Facet change set, and the build.
- `docs/evals.md` - protocols, commands, and the raw evidence.
- `docs/hardware.md` - the 30 GB host / 20 GB GPU envelope.
- `recipes/` - the exact tensor-type maps for both points.
- `scripts/` - export/splice/quantize/eval helpers.
- `eval/` - the frozen reasoning/coding/tools/vision sets and graders.
- `results/` - raw AIME/vision JSONL, HS/PPL logs, and the MTP benches.

## Status

Apache-2.0. The model cards and weights live on Hugging Face; this repository
is the method, evaluation, and benchmark record. See `LICENSE` and `NOTICE`.

- HF package:
  [SkyIsNotGreen/Facet-Qwen4-35B-A4B](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B)
- Engine: [sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp)
  (prebuilt [loom-v1.0.0](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0):
  Linux CUDA/ROCm/CPU, Windows, macOS)
