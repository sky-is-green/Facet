# Facet

Facet is the standard IQ-quantization side of the Scion/Facet work. It asks the
same questions as Scion; how small can a MoE package be? Which experts
matter? What does the whole package cost? But it answers those questions with imatrix IQ
quantization rather than ternary experts and trained corrections.

The recipe is an importance-aware IQ2/IQ3 expert mix, a Q6_K body, the full PLE
n-gram table as a separate host shard, the official MTP head, and the full F16
vision projector. The active-expert count is chosen on hard-task accuracy, not
only PPL. Both points share the table and projector.

## Packages

| package | base | body (small / quality) | table | PPL 200x512 | HS1000 | AIME-30 | MTP n=2 (top-12) |
|---|---|---:|---:|---:|---:|---:|---:|
| [Qwen4-35B-A4B](releases/qwen4-35b-a4b.md) | Qwen4-35B-A3B | 12.85 / 15.00 GB | 10.56 GB | 8.6939 / 8.4371 | 80.7 / 81.3% | 20/30 / 19/30 | 0.628 / 0.652 |

Vision150: **131/150** (DocVQA 50/50, ChartQA 48/50, MMMU 33/50) on the small
point with the F16 mmproj. The CUDA engine build is validated on an RTX 4090
(16k text + MTP).

The **2026-12 campaign** re-measured the small point at top-12 and added
context, retrieval, and serving: PPL 8.6627, HellaSwag 80.3%, WinoGrande 74.3%,
ARC-C 95.05%, ARC-E 96.97%, GSM8K 93.25% (400), IFEval 79.3% strict,
HumanEval 75.61%, MBPP 50.5% (200), and AIME-30 15/30 strict 16k / 19/30 with
a 32k extension. One card reaches 256k f16 / 512k q8_0; two cards reach 1M
q8_0. Full tables and raw cells:
[`docs/benchmark-2026-12.md`](docs/benchmark-2026-12.md) and
[`results/2026-12/`](results/2026-12).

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
- `docs/benchmark-2026-12.md` - the 2026-12 campaign report and failure modes.
- `docs/hardware.md` - the 30 GB host / 20 GB GPU envelope.
- `recipes/` - the exact tensor-type maps for both points.
- `scripts/` - export/splice/quantize/eval helpers.
- `eval/` - the frozen reasoning/coding/tools/vision sets and graders.
- `results/` - raw AIME/vision JSONL, HS/PPL logs, the MTP benches, and
  `results/2026-12/` campaign cells.

## Status

Apache-2.0. The model cards and weights live on Hugging Face; this repository
is the method, evaluation, and benchmark record. See `LICENSE` and `NOTICE`.

- HF package:
  [SkyIsNotGreen/Facet-Qwen4-35B-A4B](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B)
- Engine: [sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp)
  (prebuilt [loom-v1.0.1](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1):
  Facet/RDNA3 Linux ROCm gfx1100 and Linux/Windows CPU now; CUDA/macOS build
  from the tag. Scion stays on
  [loom-v1.0.0](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0).)
