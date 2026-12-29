# Running under 12 GB VRAM and 32 GB RAM (Strata profile; Loom backup profiles below)

Strata is the default runtime; its setup, exact-parity flags and measurements
are in the fork's
[`docs/FACET.md`](https://github.com/sky-is-green/Strata/blob/strata-facet/docs/FACET.md).
Run `./strata-setup` from a `sky-is-green/Strata` `strata-facet` checkout
(Linux x86-64, AMD ROCm, Python 3.10+ with venv, CMake, Ninja, curl, ~40 GB
free disk; the first run creates `.venv`, builds `q4_facet` and the CPU
`strata-vision` reader, and downloads the weights and F16 mmproj; `--vision
off` skips vision). D3 quality ran the full Vision150 through the CPU
`strata-vision` reader (137/150); the small Vision150 reference remains the
Loom backup measurement below.

## 0. Strata 12 GB VRAM profile (recommended)

Cap the resident expert cache; the PLE table stays on host/SSD and experts
outside the cache are computed by the CPU miss pool from the
`--mmap-experts` mapping (already the setup default).

```bash
./strata-setup --expert-cache 5376          # 12 GB card, default 32K ctx, int8 KV
# or append in the run config:  "--expert-cache", "5376"
```

Measured on one RX 7900 XT 20 GB by capping the cache with the same engine and
config (`used = 20480 MiB - "VRAM free with everything loaded"`):

| `--expert-cache` | cache GiB | VRAM used | 4K prompt prefill | long-prompt decode |
|---:|---:|---:|---:|---:|
| 10240 (`auto`, 20 GB card) | 8.98 | 15020 MiB (14.7 GiB) | 2258 tok/s | 176-192 tok/s |
| 6144 | 5.39 | 11340 MiB (11.07 GiB) | 1792 tok/s | 91.6 tok/s |
| **5376 (12 GB profile)** | **4.72** | **10650 MiB (10.40 GiB)** | **1835 tok/s** | **92.6 tok/s** |
| 4608 | 4.04 | 9960 MiB (9.73 GiB) | 1808 tok/s | 89.6 tok/s |

- 5376 slots leaves ~1.6 GiB headroom on a 12 GiB card at 32K int8 KV (6144
  slots peaks at 11.07 GiB, ~0.9 GiB headroom). CPU miss pool: 8 workers,
  52.5% resident experts; 4K-prompt prefill uses the CPU share for chunks up
  to 3072 tokens. Long decode is one 46-token completion after a 4,194-token
  prompt; host VmHWM at 16K context is ~11.3 GiB.

### D3 quality on a 20 GB card (Strata, 2026-12-29)

D3 quality body is 14,996,171,104 B (15.00 GB) with the same 10.56 GB PLE
table and 0.90 GB F16 mmproj. In the strong-gate runs (`--mmap-experts
--ple-io direct --conversation-cache-mib 0`, MTP `--spec 8`, int8 KV, fast
RDNA23, expert cache auto):

- 64K max-context config: 10,240 experts in 11.33 GiB VRAM, **3506 MiB VRAM
  free** with everything loaded; 96K config: **3092 MiB free**.
- Server startup ~14 s (warm page cache); AIME-30 27.3 min at ~200 tok/s
  decode; 64K/96K configs were used for reasoning100; no KFD eviction stalls.
- D3 uses the pure Q4_K MTP head in-body; the 12 GB `--expert-cache 5376`
  profile below is measured for the small point only, not D3.

### Strata context scaling (2026-12-28)

One RX 7900 XT 20 GB, prompt at ~85% of the context (WikiText-2 train text),
16 generated tokens, temp 0, fast RDNA3 mode + `--spec 8` (English draft vocab),
`--mmap-experts --ple-io direct --conversation-cache-mib 0 --kv-grow`,
`STRATA_KV_AUTO_RESIDENT=0` (K/V grows in VRAM; expert cache gives slots back),
`--max-context 1048576`; 16K-512K with `--kv int8`, 1M with `--kv q4_0`.

| ctx | KV | prompt tokens | prefill tok/s | decode tok/s | resident experts | VRAM used |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 16K | int8 | 13,949 | 2,698 (5.2 s) | 90.3 | 10,240 | ~16.6 GiB |
| 64K | int8 | 55,728 | 2,864 (19.5 s) | 91.2 | 9,570 | ~16.6 GiB |
| 128K | int8 | 111,434 | 2,944 (37.9 s) | 66.0 | 8,635 | ~16.6 GiB |
| 256K | int8 | 222,845 | 2,645 (84.3 s) | 48.0 | 6,698 | ~16.6 GiB |
| 512K | int8 | 445,667 | 2,437 (182.9 s) | 49.9 | 2,958 | ~16.6 GiB |
| 1M | q4_0 | 891,312 | 1,635 (545.3 s) | 39.0 | 2,223 | ~16.5 GiB |

- Prefill stays 2.4-2.9k tok/s through 512K and 1,635 tok/s at 1M. Decode
  (16 tokens) falls from ~90 tok/s at 16-64K to ~50 at 256-512K and 39.0 at
  1M as QSA/indexer work grows and fewer experts remain cached.
- VRAM stays ~16.5 GiB (3.5 GiB free on the 20 GB card): `--kv-grow` remaps
  expert-cache slots into K/V (10,240 -> 2,958 at 512K -> 2,223 at 1M q4_0).
  Host VmHWM peaks ~11.9 GiB. Without `--kv-grow` the engine defaults to host
  K/V streaming plus all experts cached (not used here).

### Strata serving concurrency (2026-12-28)

`--batch 4 --prompt-cache 0` on the fast-en-spec8 config (no loop adapter:
`--batch > 0` rejects it), int8 KV, 32K max context, all 10,240 experts cached
(4 slot sessions use 1.69 GiB; 4216 MiB VRAM free), streaming client, unique
WikiText-2 prompts at 80% of the per-slot context, 128 output tokens,
temperature 0:

| per-slot ctx | concurrency | median TTFT | span |
| ---: | ---: | ---: | ---: |
| 16K | 1 | 5.4 s | 6.3 s |
| 16K | 2 | 10.2 s | 16.6 s |
| 16K | 4 | 18.5 s | 29.5 s |
| 32K | 1 | 10.4 s | 11.2 s |
| 32K | 2 | 18.2 s | 29.0 s |
| 32K | 4 | 33.4 s | 49.8 s |

TTFT scales ~linearly with concurrency (serialized prompt reads). Steady
batch decode with all slots active (short 72-token prompt, 128 tokens each):
152 tok/s at 1, 78 (73-83) per request / 146 aggregate at 2, and 56 (49-65)
per request / 196 aggregate at 4. On long prompts decode pauses while another
slot's prompt is being read, so long-prompt per-request averages include that
pause. Artifacts are in the Strata fork docs and this repo's benchmark notes.

The Loom v1.0.1 backup profiles and the full Vision150 measurements follow.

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
| previous quality-MTP-Q4K + Q8 (historical) | 6656 | **11.0 / 11.5 GB** | 67.0 -> 69.2 tok/s | 13.4 -> 13.1 s, 987 -> 1009 tok/s | 6/6 |
| previous quality-MTP-Q4K + Q8 (historical) | 6144 | 10.6 / 11.0 GB | 60.9 -> 63.4 tok/s | 14.0 -> 13.5 s, 969 -> 978 tok/s | 6/6 |

Host VmHWM: 14.5 GiB (small-MTP-Q4K), 15.8 GiB (previous quality 6656), 16.7
GiB (previous quality 6144). Hit rates: ~94.7-95.0% for small-MTP-Q4K,
~92.1-92.2% for previous quality-6656. These Loom candidate rows are
historical; D3 quality replaces the previous quality body and has not been
profiled under this cache cap. All candidates use the same Q4 table (10.56 GB)
and a Q8_0 mmproj (0.614 GB).

## 4. Runtime recipe summary

- One GPU; `-ngl 99 -fa on -fit off -cmoe`.
- Keep the PLE table on host/SSD (`--ple`); do not put it in VRAM.
- Cap the expert cache explicitly with `MOE_EXPERT_CACHE_MIB`; use 6144 MiB
  for the full 12 GB small package (or 6912 for the small-MTP-Q4K candidate;
  the previous 6656 quality candidate is superseded by D3).
- `-ctk/-ctv f16` for 16K; use `-ctk q8_0 -ctv q8_0` for 32K under 12 GB.
- `--spec-type draft-mtp --spec-draft-n-max 2` for the MTP speedup.
- `MOE_EXPERT_HEATMAP=0` for reproducible cold benchmarks; optionally ship
  `=load` with a heatmap sidecar for faster first-turn TTFT.

Raw evidence: `work/facet-finish/logs/runtime-matrix/` (text-only cache sweep)
and `work/facet-finish/logs/runtime-ship/` + `smaller/runtime-ship/` (full
package and candidates), with the driver `work/facet-finish/eval/run_ship_runtime.py`.
