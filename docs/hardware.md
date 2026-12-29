# Hardware envelope

The release and the 2026-12 follow-up were built and evaluated on one
workstation; all runtime numbers are single-card cold-start measurements
unless noted.

- **GPU (measurement card):** one RX 7900 XT 20 GB (gfx1100, ROCm, Loom
  v1.0.1); a second card is used only for dual-GPU 1M context tests and for
  running a second benchmark.
- **Host RAM:** 30 GB on the original box; 32 GB is the shipping target. The
  PLE table (10.56 GB) stays on host/SSD and is loaded with `--ple`; it is not
  GPU-resident. The F16 projector is 0.90 GB, the Q8 candidate 0.614 GB.
- **12 GB profile (Strata, recommended):** `./strata-setup --expert-cache 5376`
  (release small body, 32K max context, int8 KV, F16 mmproj via CPU reader,
  MTP `--spec 8`): **10650 MiB (10.40 GiB) VRAM** at 32K, ~1.6 GiB headroom on
  a 12 GiB card; host VmHWM ~11.3 GiB with `--mmap-experts`. Measured by
  capping the cache on the 20 GB card; not yet run on a physical 12 GB card.
  The previous Loom backup 12 GB profile (`MOE_EXPERT_CACHE_MIB=6144`, 16K f16
  KV, MTP n=2) peaked at 11.1 GB VRAM / 11.6 GB MEM_USAGE, host VmHWM
  ~14.5-14.9 GiB. Details in [`runtime.md`](runtime.md).
- **Smaller candidates:** small-MTP-Q4K peak 11.2/11.7 GB at cache 6912
  (unpromoted candidate). The old quality-MTP-Q4K candidate is superseded by
  D3 quality. Host VmHWM 14.5-16.7 GiB depending on package/cache.
- **D3 quality on the 20 GB card (Strata, 2026-12-29):** all 10,240 experts
  resident (11.33 GiB expert cache); 3506 MiB VRAM free at 64K int8 KV and
  3092 MiB at 96K int8 KV with MTP `--spec 8`. Full strong-gate runs used
  32K/64K/96K server contexts and ~200 tok/s decode on AIME. D3's 12 GB cache
  profile is not yet measured.
- **Large-context single-card envelope (Strata, 2026-12-28):** `--kv-grow`
  keeps K/V in VRAM and remaps expert-cache slots as context grows; measured
  ~16.5 GiB VRAM at 16K-1M: int8 KV 2,698 -> 2,437 tok/s prefill at 16K ->
  512K and 39-50 tok/s decode (16 tokens), 1M q4_0 (891,312-token prompt)
  1,635 tok/s prefill / 39.0 tok/s decode with 2,223 resident experts. Loom
  backup for comparison: 16k f16 12.1 GB; 256k f16 18.0 GB; 512k q8_0
  19.0 GB; 1M q4_0 20.4 GB with `-b 128 -ub 32` (~45 min prefill).
- **Two-card 1M:** q8_0 14.3/14.1 GB per card (2109 tok/s prefill, 24.8 tok/s
  decode); f16 20.4/19.4 GB per card (tight). Use explicit
  `--split-mode layer` and `--device ROCm0,ROCm1`.
- **Strata serving concurrency (2026-12-28):** `--batch 4 --prompt-cache 0`,
  4 slots at 32K int8 KV, all 10,240 experts cached: 4.2 GiB VRAM free after
  load; median TTFT 5.4 / 10.2 / 18.5 s (16K slots, 80% prompt) and 10.4 /
  18.2 / 33.4 s (32K) at concurrency 1 / 2 / 4; steady batch decode 152 / 78 /
  56 tok/s per request (aggregate 152 / 146 / 196). Loom backup AIME-30 16K
  cap `-c 49152 -np 3` used about 13 GB VRAM on the measurement card; 32K
  confirm `-c 98304 -np 3` fits the 20 GB card. Only run one large model at a
  time on a 30 GB host; 48-64 GB is comfortable for side-by-side work.
- **CUDA:** validated on an RTX 4090 24 GB (16k text and MTP pass; 14.1 GB
  VRAM at 16k with MTP). Linux and Windows CPU packages are CI-built; CUDA and
  macOS build from the `loom-v1.0.1` tag.
- **Local box:** 2 x RX 7900 XT 20 GB, 30 GB RAM (32 GB target); the package,
  AIME screen, and Vision150 all fit and run locally.
