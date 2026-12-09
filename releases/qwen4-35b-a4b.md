# Qwen4-35B-A4B

[Back to Facet](../README.md)

The first Facet package: an own imatrix quantization of Qwen4-35B-A3B, with the
full PLE table as a separate shard and the official MTP head. Two points share
the table.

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
temperature 1.0. It is directional; the full confirm set has not been run.

## Quickstart

```bash
# engine
git clone https://github.com/sky-is-green/scion-llama.cpp
cd scion-llama.cpp
git checkout mtp/qwen4-35b        # 41be8af16
git apply ../Facet/patches/engine-facet.patch
cmake -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j

# model + table from the HF package
#   Facet-Qwen4-35B-A4B-IQ2XS-IQ2S-Q6-PLE-MTP-Q8.gguf
#   Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf

# serve the small point at the baked A4B default
./build-hip/bin/llama-server \
  -m Facet-Qwen4-35B-A4B-IQ2XS-IQ2S-Q6-PLE-MTP-Q8.gguf \
  --ple Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf \
  -c 16384 -ngl 99 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2
# for A3B speed, add --override-kv qwen4exp.expert_used_count=int:8
```

The quality point uses the IQ2S/IQ3XXS body and the F16 MTP head. `n=2` is the
robust draft depth; n=3 is about 8% faster on formulaic math and worse on code.

## Package files

- `Facet-Qwen4-35B-A4B-IQ2S-IQ3XXS-Q6-MTP-F16.gguf` - 15.00 GB, quality body.
- `Facet-Qwen4-35B-A4B-IQ2XS-IQ2S-Q6-PLE-MTP-Q8.gguf` - 12.85 GB, small body.
- `Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf` - 10.56 GB, full PLE table.

HF: https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B

The method, maps, scripts, eval set, and raw logs are in this repository. The
HF card carries the specs, file list, hashes, and benchmarks.
