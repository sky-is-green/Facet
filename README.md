# Facet-Qwen4-35B-A4B

Private working repository for the **Facet** family: imatrix-quantized Qwen4
MoE releases. **Scion** is the ternary family (ternary experts plus trained
corrections); **Facet** is the non-ternary IQ quantization family.

This repository is the method and reproduction record. The weights, the PLE
table, and the model card live in the private HF repository:

- https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B

Status: private during development, Apache-2.0. The repositories will be opened
with the release.

## Release points

| point | body | table | PPL 200x512 | HS1000 | AIME-30 | MTP n=2 |
|---|---|---:|---:|---:|---:|---:|
| quality | IQ2_S/IQ3_XXS, Q6 body, F16 MTP | 15.00 GB | **8.4371** | **81.3%** | 19/30 | 0.686 (top-8) |
| small | IQ2_XS/IQ2_S, Q6 body, Q8 MTP | **12.85 GB** | 8.6939 | 80.7% | **20/30** | 0.628 (top-12) |
| small, efficiency | per-layer 8/16 experts | 12.85 GB | 8.5844 | - | 18/30 | 0.674 |

Both points share the 10.56 GB Q4_G128 PLE n-gram table, loaded separately with
`--ple`. The release default is **12 experts/token** (A4B, about 4B active;
+0.503B expert params over the base top-8). The GGUF metadata is the base top-8,
so the release command applies the top-12 override. The per-layer 8/16 variant
is an efficiency option, not the quality default (AIME 18/30 vs 20/30).

The AIME-30 screen is 25 AIME 2025 plus 5 HMMT 2024, thinking high, 16k cap,
temperature 1.0. It is directional; the full confirm set has not been run.

## Quickstart

```bash
# 1. engine
git clone https://github.com/sky-is-green/scion-llama.cpp
cd scion-llama.cpp
git checkout mtp/qwen4-35b        # 41be8af16
git apply ../Facet-Qwen4-35B-A4B/patches/engine-facet.patch
cmake -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j

# 2. model + table from the private HF repo
#    Facet-Qwen4-35B-A4B-IQ2XS-IQ2S-Q6-PLE-MTP-Q8.gguf
#    Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf

# 3. serve the small point at the A4B default
./build-hip/bin/llama-server \
  -m Facet-Qwen4-35B-A4B-IQ2XS-IQ2S-Q6-PLE-MTP-Q8.gguf \
  --ple Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf \
  -c 16384 -ngl 99 -fa on \
  --override-kv qwen4exp.expert_used_count=int:12 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

The quality point uses the same command with the IQ2S/IQ3XXS body and the F16
MTP head. `--spec-draft-n-max 2` is the robust default; n=3 is about 8% faster
on formulaic math and worse on code.

## What is here

- `docs/method.md` - the quantization, PLE, MTP, and top-k recipe.
- `docs/engine.md` - the runtime fork, the patch, and the build.
- `docs/evals.md` - protocols, commands, and the raw evidence.
- `docs/hardware.md` - the 30 GB host / 20 GB GPU operating envelope.
- `docs/history.md` - what was tried, what won, what was closed.
- `recipes/` - the exact tensor-type maps for both points.
- `scripts/` - export/splice/quantize/eval helpers.
- `eval/` - the frozen reasoning family (100 items; the first 30 are the
  AIME/HMMT screen) and the math grader.
- `results/` - raw AIME JSONL, HS logs, and the MTP bench log.
- `patches/engine-facet.patch` - the engine changes against `41be8af16`.
- `model-card/README.md` - the source of the HF card.

## Family split

- **Scion**: ternary MoE compression with trained corrections. Ternary experts,
  grafted corrections, the Scion engine line.
- **Facet**: imatrix IQ quantization of the same base model, no ternary codec.
  A4B is the 12-expert compute class; the file name carries the quant mix.

The names are deliberately separate. A ternary result is not a Facet release,
and an IQ quant is not a Scion release.

## Provenance and license

Base: `Qwen/Qwen4-35B-A3B-FP8`, Apache-2.0. The engine is a llama.cpp fork
(MIT). The IQ recipe, tensor maps, PLE shard layout, and eval harness are
original to this project. See `LICENSE` and `NOTICE`.
