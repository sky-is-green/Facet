# Qwen4-35B-A4B

[Back to Facet](../README.md)

The first Facet package: an own imatrix quantization of Qwen4-35B-A3B, with the
full PLE table as a separate shard, the full F16 vision projector, and the
official MTP head. Two points share the table and the projector.

**Status: Apache-2.0.** The model package lives on Hugging Face; this page is
the package and benchmark record.

| point | body | table | PPL 200x512 | HS1000 | AIME-30 | MTP n=2 |
|---|---|---:|---:|---:|---:|---:|
| small | IQ2_XS/IQ2_S, Q6 body, Q8 MTP, 12.85 GB | 10.56 GB | 8.6939 | 80.7% | **20/30** | 0.628 |
| quality | IQ2_S/IQ3_XXS, Q6 body, F16 MTP, 15.00 GB | 10.56 GB | **8.4371** | **81.3%** | 19/30 | **0.652** (top-8: 0.686) |

The release default is **12 experts/token** (A4B, about 4B active; +0.503B
expert params over the base top-8), baked into the GGUF metadata. Add
`--override-kv qwen4exp.expert_used_count=int:8` for the A3B speed point. The
per-layer 8/16 variant is an efficiency option (PPL 8.5844, AIME 18/30, MTP
0.674), not the default.

The AIME-30 screen is 25 AIME 2025 plus 5 HMMT 2024, thinking high, 16k cap,
temperature 1.0. It is directional; the full 300-item/32k confirm set is a
post-release follow-up and has not been run yet. Vision150 on the small point is
131/150 (DocVQA 50/50, ChartQA 48/50, MMMU 33/50); the MMMU run uses a
1024-token answer budget, and 15 items hit that cap. The protocol and result
are in `docs/evals.md` and `results/summary.md`.

The CUDA build is validated on an RTX 4090 (24 GB, arch 89): 16k text
generation at 122 tok/s and MTP at 142.9 tok/s (short chat, acceptance 0.474).

## Quickstart

Download the prebuilt engine for your backend:

- [`loom-v1.0.1`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1)
- Linux ROCm gfx1100 plus Linux/Windows CPU are attached now; CUDA/macOS build
  from the tag. Scion users stay on
  [`loom-v1.0.0`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0).
- The binary is `./bin/llama-server` (or `./bin/llama-server.exe`).

Source build (optional):

```bash
git clone https://github.com/sky-is-green/loom-llama.cpp
cd loom-llama.cpp
git checkout loom-v1.0.1        # Facet/RDNA3 engine
cmake -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF
cmake --build build-hip -j

# CUDA single-GPU build (set the arch from nvidia-smi)
# cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
#   -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF \
#   -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_NCCL=OFF -DLLAMA_CURL=OFF
# cmake --build build-cuda -j
```

Model files:

- `Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf`
- `Facet-Qwen4-35B-A4B-table-PLE.gguf`
- `Facet-Qwen4-35B-A4B-mmproj-F16.gguf`

Serve the small point at the baked A4B default:

```bash
# source build: ./build-hip/bin or ./build-cuda/bin
./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  -c 16384 -ngl 99 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2
# vision: add --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf
# for A3B speed, add --override-kv qwen4exp.expert_used_count=int:8
```

The quality point uses the IQ2S/IQ3XXS body and the F16 MTP head. `n=2` is the
robust draft depth; n=3 is about 8% faster on formulaic math and worse on code.

## Package files

- `Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf` - 15.00 GB, quality body.
- `Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf` - 12.85 GB, small body.
- `Facet-Qwen4-35B-A4B-table-PLE.gguf` - 10.56 GB, full PLE table.
- `Facet-Qwen4-35B-A4B-mmproj-F16.gguf` - 0.90 GB, full 27-block vision tower.

Totals: 26.46 GB (quality), 24.31 GB (small), including the table and projector.

HF:
[SkyIsNotGreen/Facet-Qwen4-35B-A4B](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B)

The method, maps, scripts, eval set, and raw logs are in this repository. The
HF card carries the specs, file list, hashes, and benchmarks. The vision150
protocol and result are in `docs/evals.md`.
