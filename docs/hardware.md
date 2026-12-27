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
- **12 GB ship profile (release small):** `MOE_EXPERT_CACHE_MIB=6144`, 16K f16
  KV, MTP n=2, F16 mmproj: peak **11.1 GB VRAM / 11.6 GB MEM_USAGE**, host
  VmHWM ~14.5-14.9 GiB. 32K q8_0 profile: 11.2/11.6 GB peak. Details in
  [`runtime.md`](runtime.md).
- **Smaller candidates:** small-MTP-Q4K peak 11.2/11.7 GB at cache 6912;
  quality-MTP-Q4K peak 11.0/11.5 GB at cache 6656. Host VmHWM 14.5-16.7 GiB
  depending on package/cache.
- **Large-context single-card envelope:** 16k f16 12.1 GB; 256k f16 18.0 GB;
  512k q8_0 19.0 GB; 1M q4_0 20.4 GB with `-b 128 -ub 32` (~45 min prefill).
- **Two-card 1M:** q8_0 14.3/14.1 GB per card (2109 tok/s prefill, 24.8 tok/s
  decode); f16 20.4/19.4 GB per card (tight). Use explicit
  `--split-mode layer` and `--device ROCm0,ROCm1`.
- **AIME / server concurrency:** AIME-30 16K cap `-c 49152 -np 3` uses about
  13 GB VRAM on the measurement card; 32K confirm `-c 98304 -np 3` fits the
  20 GB card. Only run one large model at a time on a 30 GB host; 48-64 GB is
  comfortable for side-by-side work.
- **CUDA:** validated on an RTX 4090 24 GB (16k text and MTP pass; 14.1 GB
  VRAM at 16k with MTP). Linux and Windows CPU packages are CI-built; CUDA and
  macOS build from the `loom-v1.0.1` tag.
- **Local box:** 2 x RX 7900 XT 20 GB, 30 GB RAM (32 GB target); the package,
  AIME screen, and Vision150 all fit and run locally.
