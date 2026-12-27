# Qwen4-35B-A4B

[Back to Facet](../README.md)

The first released Facet package: an importance-aware IQ quantization of the
official `Qwen/Qwen4-35B-A3B-FP8` checkpoint, baked at **12 active
experts/token** (A4B), with the full PLE n-gram table as a separate host/SSD
shard, the official MTP head, and the full 27-block vision projector. It is
the first worked instance of the general Facet quantization-codebook recipe.
Two released points share the table and projector. The selection record is in
[`../docs/selection.md`](../docs/selection.md); exact builds are in
[`../docs/method.md`](../docs/method.md); protocols are in
[`../docs/evals.md`](../docs/evals.md); serving profiles are in
[`../docs/runtime.md`](../docs/runtime.md).

## Released points

| point | body | total package | PPL 200x512 | HS1000 | AIME-30 | MTP n=2 |
|---|---:|---:|---:|---:|---:|---:|
| **small** - IQ2_XS/IQ2_S, Q6_K, Q8 MTP | 12.85 GB | 23.41 GB | 8.6939 release / 8.6627 campaign | 80.7% / 80.3% | **20/30** release; 15/30 strict campaign, 19/30 with 32K ext. | 0.628 |
| **quality** - IQ2_S/IQ3_XXS, Q6_K, F16 MTP | 15.00 GB | 25.56 GB | **8.4371** | **81.3%** | 19/30 | **0.652** |

Package totals include the 10.56 GB Q4_G128 table and the 0.90 GB F16 vision
projector. Small also measured WinoGrande **74.3%** in the 2026-12 campaign;
quality measured 73.9% in the Dec PLE/competitor gate. Vision150 on small
with F16 mmproj is **131/150** (DocVQA 50/50, ChartQA 48/50, MMMU 33/50; 15
MMMU items hit the 1024-token cap). The AIME 20/30 release screen and 15/30
campaign screen are different temperature-1.0 draws; the campaign extended 12
capped items to 32K and solved 4 of them (19/30).

## Why these two points

- **Top-12 default.** Same weights, more active experts per token; small drops
  from 20/30 to 14/30 AIME at top-8 and quality from 8.4371 to 8.9543 PPL at
  top-8. Top-16 is flat and loses speed.
- **Body and table decisions.** Q6_K body and Q5_K embedding/head survive
  shrink A/B (Q5/Q4 body cost +1.6-2.1% PPL, Q4 head +1.1%). The full Q4_G128
  table stays on host/SSD; Q8/BF16 tables bought no capability (see
  [`selection.md`](../docs/selection.md) §3).
- **Quality is the capability point; small is the size point.** At matched
  size versus Unsloth/ISTA the PPL order did not predict HellaSwag/WinoGrande/
  AIME; see [`selection.md`](../docs/selection.md) §4 for paired deltas.

## Files

- `Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf` - 15.00 GB body
- `Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf` - 12.85 GB body
- `Facet-Qwen4-35B-A4B-table-PLE.gguf` - 10.56 GB full PLE table
- `Facet-Qwen4-35B-A4B-mmproj-F16.gguf` - 0.90 GB full 27-block vision tower

Totals: **24.31 GB (small)** and **26.46 GB (quality)**. The table stays on
host/SSD: Strata loads it with `--ple-gguf` (set by `strata-setup`); the Loom
backup loads it with `--ple` and the projector with `--mmproj`.

HF:
[SkyIsNotGreen/Facet-Qwen4-35B-A4B](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B)

## Quickstart

### Strata (recommended, Linux ROCm/HIP)

Requirements: Linux x86-64 with AMD ROCm (`hipconfig`, `rocminfo`), Python
3.10+ with `venv`, CMake, Ninja, curl, and about 40 GB free disk for the small
point (~45 GB for quality). The first run creates `.venv`, builds `q4_facet`,
and downloads the weights; no prebuilt engine or model files are required.

```bash
git clone -b strata-facet https://github.com/sky-is-green/Strata
cd Strata
./strata-setup                 # small, 32K context, stock single-pass
./strata-setup --loop          # optional T=2 loop adapter (thinking requests)
```

`strata-setup` builds the `q4_facet` engine and CPU `strata-vision` reader,
downloads the released body, Q4_0_G128 table and F16 mmproj, prepares the
40-layer trunk view, native pack and in-file MTP runtime, and serves the
OpenAI/Anthropic-compatible API on `http://127.0.0.1:8080`. Use `--size quality`
for the 15.00 GB body, `--models-dir DIR` for files already on disk,
`--context N`, `--port N`, `--draft-vocab en|cjk`, `--vision cpu|off`,
`--vision-tokens N`, or `--no-start`. Vision is enabled by default with the
CPU reader; the full Vision150 benchmark remains on Loom. Setup notes and
measurements:
[`Strata docs/FACET.md`](https://github.com/sky-is-green/Strata/blob/strata-facet/docs/FACET.md).

On one RX 7900 XT, the frozen 32K AIME-30 screen scored **21/30 with 0 caps**
for both Strata stock (29.7 min) and loop T=2 (47.3 min), against 20/30 with 4
caps (109.9 min) for Loom small; long decode was 176-192 tok/s stock and
110-111 tok/s loop T=2.

### Loom backup (llama.cpp, 12 GB / 16K profile)

Use [Loom v1.0.1](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1)
(the `Q4_0_G128` type and `--ple` alias are Loom features); needed for vision,
other platforms and the llama.cpp server.

```bash
# 12 GB / 16K profile: small body + Q4 table + F16 mmproj + MTP n=2
export MOE_EXPERT_CACHE_MIB=6144 MOE_EXPERT_HEATMAP=0
./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf --image-min-tokens 1024 \
  -c 16384 -np 1 -ngl 99 -fa on -fit off -cmoe --jinja \
  -ctk f16 -ctv f16 --spec-type draft-mtp --spec-draft-n-max 2 \
  --host 127.0.0.1 --port 8080
```

- **Peak**: 11.1 GB VRAM / 11.6 GB MEM_USAGE across chat, a 13.2K prompt and
  vision smoke; host VmHWM ~14.5-14.9 GiB. Warm decode 77 -> 80 tok/s; 6/6
  vision smoke.
- **32K profile**: same command with `-c 32768 -ctk q8_0 -ctv q8_0`; peak
  11.2 / 11.6 GB; 27.7K prompt prefill 1041 tok/s, decode 60-68 tok/s.
- Text only: drop `--mmproj`. Build from source: see [`../docs/engine.md`](../docs/engine.md).
- **A3B speed point:** released files bake a per-layer `expert_used_count`
  array, so the scalar `--override-kv qwen4exp.expert_used_count=int:8` does
  not affect them. Patch/bake the metadata array (or use a scalar top-8 file)
  for A/B tests; `scripts/set_layer_k.py` bakes the array.

## Benchmarks and selection evidence

The 2026-12-24..26 cap-extended, harness-audited comparison of small and
quality is in [`../docs/strong-gate.md`](../docs/strong-gate.md); it supersedes
stored cap-treated numbers but does not change the released files.

The 2026-12-10 release and campaign numbers are in
[`../docs/benchmark-2026-12.md`](../docs/benchmark-2026-12.md) (Tier A,
context, NIAH, serving) and raw files under [`../results/`](../results).
The 2026-12-21..23 follow-up added:

- **PLE precision A/B** (same small body): Q4_G128 9.1542 / HS 80.3 / WG
  74.3; Q8_0 9.1311 / 80.6 / 73.8; BF16 9.1322 / 80.0 / 73.6. Paired HS/WG all
  ns; BF16 AIME trend +5/90 p=.33 and 100-item confirm 57 vs 52 (p=.30).
- **Matched-size competition** (20x512): Unsloth UD-IQ2_XXS 8.2308 PPL / HS
  80.7 / WG 72.5 / AIME 15; ISTA IQ3_XXS 8.6494 / HS 83.3 / WG 72.7 / AIME 18.
  Paired deltas and the "PPL != capability" conclusion are in
  [`../docs/selection.md`](../docs/selection.md) §4.
- **Matched-byte allocation** and **shrink sweep**: tail-20 is the
  PPL-efficient bit spend; Q6_K/Q5_K stay; Q4_K MTP and Q8_0 mmproj are the
  shrink levers. MACaQ-R external/allocation/refinement follow-up is recorded
  in [`../docs/selection.md`](../docs/selection.md) §7.

### Shrink candidates (not released yet)

| candidate | body | + Q8 mmproj | + table | core | evidence |
|---|---:|---:|---:|---|---|
| **small-MTP-Q4K** | 12.427 GB | 13.041 GB | 23.601 GB | Q6_K/Q5_K + Q4_K MTP; core unchanged | -0.712 GB vs release small; MTP acc 0.567 vs 0.5625; runtime peak 11.2/11.7 GB at cache 6912 |
| **quality-MTP-Q4K** | 13.769 GB | 14.383 GB | 24.943 GB | quality + Q4_K MTP | -1.517 GB; core unchanged; cache 6656 peak 11.0/11.5 GB |

Candidate files live in the working candidate set; the released HF files are
unchanged pending promotion. See [`../docs/runtime.md`](../docs/runtime.md)
for all candidate runtime rows.

## Limitations and open evidence

- Full 300-item/32k confirm (100 reasoning + 100 coding + 100 tools): only the
  reasoning third has been run (for release small and the PLE Q4/BF16 A/B);
  coding and tools remain open.
- The 30-item AIME screen is directional; small/quality AIME draws differ by
  temperature-1.0 variance.
- MMMU vision150: 15/50 items capped at 1024 tokens; Vision150 F16 mmproj run
  covers the release small point (131/150).
- Single-card context: 256k f16 / 512k q8_0; 1M q4_0 works only with
  `-b 128 -ub 32` and is slow (~45 min prefill). Two-card 1M q8_0 is the
  practical 1M profile.
- RULER/LongBench/long summarization and full GSM8K (1319) / MBPP (500) remain
  open.
- Strata runtime coverage: the `q4_facet` path is hardware-verified on Linux
  ROCm gfx1100 only; vision is smoke-tested with the CPU `strata-vision`
  reader and full Vision150 is measured on Loom only; the Strata strong-gate
  screen covers the small point. The 12 GB Strata profile is not yet measured.
- Loom backup platform coverage: Linux ROCm gfx1100 hardware-verified;
  Linux/Windows CPU packages CI-built; CUDA path smoke-tested on RTX 4090;
  CUDA/macOS build from the tag.

## License

Apache-2.0, inherited from the base model. See `LICENSE` and `NOTICE`.
Base weights: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
and [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
Default engine: [sky-is-green/Strata](https://github.com/sky-is-green/Strata)
(`strata-facet` branch, MIT). Backup engine:
[sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp)
v1.0.1 (MIT).
