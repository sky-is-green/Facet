# Evaluation evidence

Both points use the patched
[loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp) engine
([`loom-v1.0.0`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0))
and `Facet-Qwen4-35B-A4B-table-PLE.gguf` (`--ple`). The release metadata is
baked at 12 experts/token (A4B); `--override-kv qwen4exp.expert_used_count=int:8`
selects the A3B speed point.

On the HF package these files live under `eval/`; in the repository they live
under `results/`.

## AIME/HMMT 30-item screen

The first 30 items of the frozen reasoning family (25 AIME 2025 + 5 HMMT
2024), thinking high, temperature 1.0, 16k cap.

| file | point | experts | correct |
|---|---|---|---:|
| `aime30-quality-top8.jsonl` | quality | top-8 | 19/30 |
| `aime30-quality-top12.jsonl` | quality | top-12 | 19/30 |
| `aime30-small-top8.jsonl` | small | top-8 | 14/30 |
| `aime30-small-top12.jsonl` | small | top-12 | 20/30 |
| `aime30-small-k8-16.jsonl` | small | per-layer 8/16 | 18/30 |

## HellaSwag

| file | point | experts | accuracy |
|---|---|---|---:|
| `hellaswag1000.log` | quality | top-8 | 79.7% |
| `hs-quality-top12.log` | quality | top-12 | 81.3% |
| `hs-small-top12.log` | small | top-12 | 80.7% |

1000 tasks, `--hellaswag`.

## MTP

| file | point | head | n | acceptance | wall |
|---|---|---|---:|---:|---:|
| `mtp-compiler-n2-top12.log` | quality | F16 | 2 | 0.652 | 6.07 s / 512 |
| `mtp-compiler-n2.log` | quality | F16 | 2 | 0.686 | 5.40 s / 512 |
| `mtp-compiler-n3.log` | quality | F16 | 3 | 0.580 | 5.47 s / 512 |
| `mtp-small-q8-top8.log` | small | Q8 | 2 | 0.575 | 5.86 s / 512 |
| `mtp-small-q8-top12.log` | small | Q8 | 2 | 0.628 | 5.99 s / 512 |
| `mtp-small-q8-k8-16.log` | small | Q8 | 2 | 0.674 | 5.88 s / 512 |
| `mtp-small-f16-top8.log` | small | F16 | 2 | 0.543 | 6.28 s / 512 |
| `mtp-small-nospec.log` | small | none | - | - | 63.6 t/s |

Fixed 36-token compiler prompt, 512 completion tokens, greedy.

## Vision150

| file | subset | correct | n |
|---|---|---:|---:|
| `vision150-small-top12.jsonl` | DocVQA | 50 | 50 |
| `vision150-small-top12.jsonl` | ChartQA | 48 | 50 |
| `vision150-small-top12.jsonl` | MMMU | 33 | 50 |
| `vision150-small-top12.jsonl` | **all** | **131** | **150** |

Frozen 50 DocVQA + 50 ChartQA + 50 MMMU, F16 mmproj, temperature 0, thinking
high, 1024 completion tokens (MMMU raised from the frozen 64 cap; this model
reasons before the option letter). DocVQA is ANLS >= 0.5; ChartQA is 5%
numeric relaxation or normalized exact; MMMU is the option letter. 15/50 MMMU
items hit the 1024 cap and are counted as misses; raise the cap for longer
reasoning. Images are not redistributed; the frozen items and manifest are in
the GitHub repo.

## PPL

| file | point | experts | PPL 200x512 |
|---|---|---|---:|
| `wikitext-200x512.log` | quality | top-8 | 8.9543 |
| `ppl-quality-top12.log` | quality | top-12 | 8.4371 |
| `ppl-small-top12.log` | small | top-12 | 8.6939 |

`llama-perplexity` on wikitext-2 train, `-c 512 -b 512`, 200 chunks.

The 30-item screen is directional; the full 300-item/32k confirm set has not
been run. A one-item difference is noise. AIME runs use temperature 1.0 and no
fixed seed.
