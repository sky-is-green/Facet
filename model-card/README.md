---
library_name: llama.cpp
model_name: Facet-Qwen4-35B-A4B
base_model: Qwen/Qwen4-35B-A3B-FP8
base_model_relation: quantized
license: apache-2.0
language:
- en
- zh
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- qwen4
- moe
- ple
- ngram
- quantized
- facet
- iq2_s
- iq3_xxs
- iq2_xs
- mtp
- a4b
---

# Facet-Qwen4-35B-A4B

> **Status: public release. Hard-task evidence is a 30-item AIME screen, not
> the full confirm set.**

Facet is the **non-ternary imatrix quantization** family for Qwen4 MoE. Scion
is the ternary family (ternary experts plus trained corrections); this release
does not use a ternary codec.

Two points share one 10.56 GB PLE table. The release default is **12
experts/token** (A4B, about 4B active; +0.503B expert params over the base
top-8). The GGUF metadata is baked at top-12; use the override below for the
A3B speed point.

## Files

| file | size | contents |
|---|---:|---|
| `Facet-Qwen4-35B-A4B-IQ2S-IQ3XXS-Q6-MTP-F16.gguf` | 15.00 GB | quality body, F16 MTP |
| `Facet-Qwen4-35B-A4B-IQ2XS-IQ2S-Q6-PLE-MTP-Q8.gguf` | 12.85 GB | small body, Q8 MTP |
| `Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf` | 10.56 GB | full PLE n-gram table |

Totals: 25.55 GB (quality), 23.41 GB (small), including the table. The table
stays on host/SSD and is loaded with `--ple`.

## Active experts

| experts/token | active expert params | class |
|---|---:|---|
| 8 (base) | 1.007B | A3B |
| **12 (default)** | **1.510B** | **A4B** |
| 16 | 2.013B | A5B |

Per-expert: 3 x 2048 x 512 = 3.15M params; 256 experts x 40 layers = 32.21B
expert params total.

## Container mix

| group | quality | small |
|---|---|---|
| routed experts | IQ2_S gate/up, IQ3_XXS down | IQ2_XS gate/up, IQ2_S down |
| shared expert | Q8_0 | Q8_0 |
| router | F16 | F16 |
| attention/dense | Q6_K | Q6_K |
| token embd / head | Q5_K | Q5_K |
| MTP | F16 | Q8_0 |
| PLE table | Q4_G128 (full) | Q4_G128 (full) |

The MTP block is the official Qwen4 2026-12-08 head. The head is strongly
quantization-sensitive: F16 0.686 acceptance at top-8 (0.652 at the baked
top-12), Q8_0 0.585. On the small body Q8 is at least as good as F16 within
noise and saves 0.81 GB.

## Benchmarks

| point | experts | PPL 200x512 | HS1000 | AIME-30 | MTP n=2 |
|---|---|---:|---:|---:|---:|
| quality | top-8 | 8.9543 | 79.7% | 19/30 | 0.686 |
| quality | **top-12** | **8.4371** | **81.3%** | 19/30 | 0.652 |
| quality | top-16 | 8.4393 | - | - | - |
| small | top-8 | 9.3012 | - | 14/30 | 0.575 |
| small | **top-12** | 8.6939 | 80.7% | **20/30** | 0.628 |
| small | per-layer 8/16 | **8.5844** | - | 18/30 | **0.674** |

The small body is much more sensitive to the expert count: top-8 gives 14/30,
top-12 gives 20/30. The per-layer 8/16 schedule (8 experts on the first 20
layers, 16 on the last 20) buys PPL and MTP acceptance at the same average
count, but loses AIME items, so it is an efficiency option, not the default.

Quality MTP at the baked top-12 is 0.652 (6.07 s / 512 tokens); the top-8
override measured 0.686 (5.40 s / 512). Top-12 trades a little draft speed for
the quality point.

The AIME screen is 25 AIME 2025 plus 5 HMMT 2024, thinking high, temperature
1.0, 16k cap. It is directional; the full 300-item/32k confirm set has not been
run.

## Runtime

Mainline llama.cpp does not support the Qwen4 architecture. Use the patched
fork (branch `mtp/qwen4-35b` plus `patches/engine-facet.patch`):

```bash
./build-hip/bin/llama-server \
  -m Facet-Qwen4-35B-A4B-IQ2XS-IQ2S-Q6-PLE-MTP-Q8.gguf \
  --ple Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf \
  -c 16384 -ngl 99 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2
# metadata is baked at top-12; for the A3B speed point add:
#   --override-kv qwen4exp.expert_used_count=int:8
```

The quality point uses the IQ2S/IQ3XXS body and the F16 MTP head. `n=2` is the
robust draft depth; n=3 is about 8% faster on formulaic math and worse on code.

## Reproduction

Method, engine patch, tensor maps, eval set, and raw results:

- https://github.com/sky-is-green/Facet

## Known limits

- **Text only.** No vision mmproj.
- **Screen, not confirm.** 30 items at 16k, not the full confirm set.
- **Top-12 baked.** The file metadata is top-12; top-8 is a runtime override.
- **Separate table.** The PLE table is a second file and must stay on host/SSD.
- **Patched runtime.** The Qwen4 fork is not upstream; use the patched build.

## Provenance

- Base: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B),
  FP8 weights from `Qwen/Qwen4-35B-A3B-FP8`. Apache-2.0.
- Engine: `sky-is-green/scion-llama.cpp` (llama.cpp fork, MIT).
- Exporter and training tools: [`sky-is-green/scion`](https://github.com/sky-is-green/scion).

See `NOTICE` for attribution and `LICENSE` for the license.
