# Running under 12 GB VRAM and 32 GB RAM (Loom backup profiles)

Strata is the default runtime; its setup, exact-parity flags and measurements
(on a 20 GB card, where all 10,240 experts fit in VRAM) are in the fork's
[`docs/FACET.md`](https://github.com/sky-is-green/Strata/blob/strata-facet/docs/FACET.md).
Run `./strata-setup` from a `sky-is-green/Strata` `strata-facet` checkout
(Linux x86-64, AMD ROCm, Python 3.10+ with venv, CMake, Ninja, curl, ~40 GB
free disk; the first run creates `.venv`, builds `q4_facet` and the CPU
`strata-vision` reader, and downloads the weights and F16 mmproj; `--vision
off` skips vision). The profiles below are the Loom v1.0.1 backup runtime's
12 GB / 32 GB-host results and the full Vision150 measurements; Strata's
vision path is smoke-tested only so far.

All numbers here were measured on one RX 7900 XT 20 GB (gfx1100), Loom v1.0.1
(`loom-scion-absorb/build-hip-release`), with the small body, the Q4_G128 PLE
table and the shipped vision projector + MTP where noted. "VRAM" is
`amd-smi` VRAM; "MEM_USAGE" in parentheses includes GTT. Host RAM is the
server's VmHWM.

The PLE table (10.56 GB) stays on host/SSD and is loaded with `--ple` (Strata
passes it as `--ple-gguf` with `--ple-io direct`); it is not part of VRAM
residency. The `small`/`quality` bodies are baked top-12.

## 1. 12 GB ship profile

Canonical full-package profile (small body + Q4 table + F16 mmproj + MTP n=2):

```bash
export MOE_EXPERT_CACHE_MIB=6144       # arena cap for the expert hot set
export MOE_EXPERT_HEATMAP=0            # clean cold start; omit or =load to seed
./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  --image-min-tokens 1024 \
  -c 16384 -np 1 -ngl 99 -fa on -fit off -cmoe --jinja \
  -ctk f16 -ctv f16 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

- **Peak**: **11.1 GB VRAM / 11.6 GB MEM_USAGE** across cold/warm 8-prompt
  chat, a 13.2K-token prompt and 6 vision items. Host VmHWM ~14.5-14.9 GiB;
  32 GB RAM is comfortable.
- **Warm decode**: 77.0 -> 80.2 tok/s; 13.2K prompt TTFT 13.2 -> 12.4 s,
  prefill 1011 -> 1063 tok/s, decode 60 -> 65 tok/s.
- **Vision smoke**: 6/6 (2 each DocVQA/ChartQA/MMMU), mean prompt 1449 tokens,
  TTFT 2.9 s, prefill 543 tok/s, decode 76 tok/s, 91.4% arena hit.
- **Why 6144 MiB**: it is the largest cache that remains cleanly under 12 GB
  with vision + MTP loaded. Load-only scan at 16K f16:

| cache env | load VRAM / MEM_USAGE |
|---:|---:|
| 6144 MiB | 10.5 / 11.0 GB |
| 6656 MiB | 11.0 / 11.5 GB |
| 6912 MiB | 11.3 / 11.7 GB |
| 7168 MiB | 11.5 / 12.0 GB |
| 7680 MiB | 12.0 / 12.5 GB |
| 8192 MiB | 12.5 / 13.0 GB |

6656 MiB peaks at 12.0 GB MEM_USAGE under the full workload; 8192 MiB reaches
12.5 / 13.0 GB at load. Values 1-2047 MiB abort at load with
"too small; the expert cache needs at least 2048 MiB/device". `MOE_EXPERT_CACHE_MIB`
is the working knob (the CLI `--moe-cache-mib` did not cap the Loom arena in
our tests).

### Optional 32K profile

Same small package, q8_0 KV:

```bash
export MOE_EXPERT_CACHE_MIB=6144
./bin/llama-server -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  --image-min-tokens 1024 -c 32768 -np 1 -ngl 99 -fa on -fit off -cmoe --jinja \
  -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2
```

Load 10.6 / 11.0 GB, peak **11.2 GB VRAM / 11.6 GB MEM_USAGE**; 27.7K-token
TTFT 26.6 -> 26.5 s, prefill 1041 -> 1044 tok/s, decode 60 -> 68 tok/s,
vision smoke 6/6. 32K f16 KV peaks at 12.0 GB (boundary, not strict sub-12).

### MTP on vs off (6144 MiB, 16K f16)

| MTP | load | peak | warm decode | long prompt decode |
|---|---:|---:|---:|---:|
| off | 9.6 / 10.1 GB | 9.8 / 10.3 GB | 58.4 / 60.1 tok/s | 47 / 52 tok/s |
| **n=2** | 10.5 / 11.0 GB | **11.1 / 11.6 GB** | **77.0 / 80.2 tok/s** | **60 / 65 tok/s** |

MTP n=2 costs about +1.3 GB peak MEM_USAGE and buys ~+32% warm decode and
~+26-28% long-prompt decode. Draft acceptance stays around 0.64-0.75 on this
workload (0.679 warm, 0.636 long, 0.748 vision). Keep n=2; n=3 is
content-dependent and was only faster on formulaic math.

### Warm start and the expert heatmap sidecar

`MOE_EXPERT_HEATMAP=0` gives a clean cold start. Default (`1`) loads/seeds the
sidecar; `MOE_EXPERT_HEATMAP=load` reads it without writing. Cold start is
already ~91.7% hit because of the MTP verify band + prompt seed. Loading the
sidecar raises first-prompt hit 91.0 -> 95.0%, pass-1 mean to 92.4%, and cuts
first-turn TTFT 1.71 -> 0.60 s (pass-1 mean), with the same 11.1/11.6 GB peak.
Warm pass-2 TTFT drops 0.74 -> 0.44 s and decode rises 77 -> 80 tok/s.
Two-turn chat reused 1396 cached tokens for 21 new tokens at 0.316 s TTFT,
89.9% hit. The heatmap sidecar is an optional warm-start optimisation, not
required for correctness.

## 2. Cache sweep (text-only, 4K, MTP off, small + Q4)

Eight frozen mixed prompts, temp 0, 192 decode tokens each, sequential,
`-c 4096 -ngl 99 -fa on -fit off -cmoe`, `MOE_EXPERT_HEATMAP=0`.

| cache env | actual arena | aggregate hit | VRAM end | host VmHWM | decode tok/s | prefill tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (stream) | - | - | 2.8 (3.0) GB | 11.4 GB | 18.0 | 95 |
| 2048 MiB | 1581 MiB | 68.2% | 5.0 (5.3) GB | 11.5 GB | 36.9 | 124 |
| 3072 MiB | 2623 MiB | 78.2% | 6.0 (6.3) GB | 11.5 GB | 44.0 | 129 |
| 4096 MiB | 3630 MiB | 84.8% | 7.0 (7.3) GB | 11.5 GB | 50.7 | 142 |
| **6144 MiB** | 5678 MiB | **93.2%** | **8.9 (9.3) GB** | 11.5 GB | **61.1** | 189 |
| 8192 MiB | 7727 MiB | **97.4%** | **10.9 (11.3) GB** | 11.6 GB | **68.2** | 211 |
| 9216 MiB | 8769 MiB | 98.2% | 11.8 (12.3) GB | 11.6 GB | 69.0 | 243 |
| auto (unset) | 9200 MiB | 100% residency | 18.2 (18.8) GB | 11.6 GB | 77.9 | 256 |

- The knee is between 6 and 8 GiB: 6144 -> 8192 buys +4.2 hit points and +7
  tok/s for +1.1 GB; 8192 -> 9216 buys only +0.8 hit and +0.8 tok/s for
  +0.9 GB and crosses 12 GB MEM_USAGE. In the text-only sweep, 8192 is the
  fastest clean sub-12 point (the full vision+MTP package needs 6144).
- Cache auto is not a 12 GB ship setting: it maps the whole ~9.2 GiB host set
  and reaches 18.2 GB VRAM / 18.8 GB MEM_USAGE (the speed ceiling).
- 0 cache is a viable 2.7-2.8 GB VRAM fallback at ~18 tok/s.

## 3. Smaller candidates under 12 GB

Full workload (16K f16 KV, MTP n=2, Q8 mmproj, `-cmoe`), same protocol as §1:

| package | cache | peak VRAM / MEM_USAGE | warm decode | 13.2K prompt | vision |
|---|---:|---:|---|---|---|
| small-MTP-Q4K + Q8 mmproj | 6912 | **11.2 / 11.7 GB** | 86.8 -> 92.9 tok/s | 11.9 -> 11.7 s, 1114 -> 1131 tok/s | 6/6 |
| quality-MTP-Q4K + Q8 mmproj | 6656 | **11.0 / 11.5 GB** | 67.0 -> 69.2 tok/s | 13.4 -> 13.1 s, 987 -> 1009 tok/s | 6/6 |
| quality-MTP-Q4K + Q8 mmproj | 6144 | 10.6 / 11.0 GB | 60.9 -> 63.4 tok/s | 14.0 -> 13.5 s, 969 -> 978 tok/s | 6/6 |

Host VmHWM: 14.5 GiB (small-MTP-Q4K), 15.8 GiB (quality 6656), 16.7 GiB
(quality 6144). Hit rates: ~94.7-95.0% for small-MTP-Q4K, ~92.1-92.2% for
quality-6656. All candidates use the same Q4 table (10.56 GB) and a Q8_0
mmproj (0.614 GB).

## 4. Runtime recipe summary

- One GPU; `-ngl 99 -fa on -fit off -cmoe`.
- Keep the PLE table on host/SSD (`--ple`); do not put it in VRAM.
- Cap the expert cache explicitly with `MOE_EXPERT_CACHE_MIB`; use 6144 MiB
  for the full 12 GB package (or 6912 for the smaller candidates, 6656 for the
  slim quality candidate).
- `-ctk/-ctv f16` for 16K; use `-ctk q8_0 -ctv q8_0` for 32K under 12 GB.
- `--spec-type draft-mtp --spec-draft-n-max 2` for the MTP speedup.
- `MOE_EXPERT_HEATMAP=0` for reproducible cold benchmarks; optionally ship
  `=load` with a heatmap sidecar for faster first-turn TTFT.

Raw evidence: `work/facet-finish/logs/runtime-matrix/` (text-only cache sweep)
and `work/facet-finish/logs/runtime-ship/` + `smaller/runtime-ship/` (full
package and candidates), with the driver `work/facet-finish/eval/run_ship_runtime.py`.
