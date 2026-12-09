# Facet

Facet builds the **smallest and most intelligent GGUF packages**.

The idea is simple: do not ship a bigger file for a better benchmark. Quantize
with an importance-aware recipe, keep the expensive memory (the PLE n-gram
table) as a separate host shard, and choose the active-expert count that
actually moves hard-task accuracy. Measure the whole package, not just PPL.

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

## What "smallest and most intelligent" means

- **Total package, not body only.** The 10.56 GB table and the 0.90 GB vision
  projector are part of the package; the table stays on host/SSD.
- **Hard tasks, not only PPL.** The 30-item AIME/HMMT screen is the directional
  check; the full 300-item/32k confirm set is a post-release follow-up.
- **Importance-aware quantization.** The IQ2/IQ3 mix is chosen per tensor
  group, with the full table, the F16 vision tower, and the F16/Q8 MTP head.
- **Active experts are measured.** Top-8, top-12, top-16, and a per-layer 8/16
  schedule were all run; 12 is the default, 8/16 is an efficiency option.
- **Vision is included.** The full 27-block F16 projector is a separate shard;
  the text body stays quantized.
- **Every number has a log.** The HF card holds the specs and benchmarks; this
  repo holds the method, scripts, raw JSONL, and logs.

## Repository layout

- `releases/` - package-specific pages (starting with Qwen4-35B-A4B).
- `docs/method.md` - the export, imatrix, tensor maps, PLE, MTP, vision, and top-k recipe.
- `docs/engine.md` - the runtime fork, the patch, and the build.
- `docs/evals.md` - protocols, commands, and the raw evidence.
- `docs/hardware.md` - the 30 GB host / 20 GB GPU envelope.
- `docs/history.md` - what was tried, what won, what was closed.
- `docs/release-gates.md` - the public-flip gate list.
- `recipes/` - the exact tensor-type maps for both points.
- `scripts/` - export/splice/quantize/eval helpers.
- `eval/` - the frozen reasoning/coding/tools/vision sets and graders.
- `results/` - raw AIME/vision JSONL, HS/PPL logs, and the MTP benches.
- `patches/engine-facet.patch` - the engine changes against `41be8af16`.
- `model-card/` - the source of the HF card, the sums, and the eval README.

## Family naming

- **Facet**: imatrix IQ quantization, non-ternary. This repository.
- **Scion**: ternary experts plus trained corrections. A separate family and
  a [separate repository](https://github.com/sky-is-green/scion); a ternary
  result is not a Facet package.

## Status

Pre-release, private. Not published. G1 (CUDA build), G2 (vision), and G4
(docs) are closed; the only remaining step is the explicit visibility flip.
The full 300-item/32k confirm is a post-release follow-up, not a flip gate.
Apache-2.0. See `LICENSE` and `NOTICE`.

- HF package (private):
  [SkyIsNotGreen/Facet-Qwen4-35B-A4B](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B)
- Engine: [sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp)
  (prebuilt [loom-v1.0.0](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0):
  Linux CUDA/ROCm/CPU, Windows, macOS)
- Release gates: [docs/release-gates.md](docs/release-gates.md)
