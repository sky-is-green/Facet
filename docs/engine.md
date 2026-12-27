# Engine

## Strata (default runtime)

Facet's default recommended runtime is the
[`strata-facet` fork](https://github.com/sky-is-green/Strata/tree/strata-facet)
of [sky-is-green/Strata](https://github.com/sky-is-green/Strata).

Requirements: Linux x86-64 with AMD ROCm (`hipconfig`, `rocminfo`), Python
3.10+ with `venv`, CMake, Ninja, curl, and about 40 GB free disk for the small
point (~45 GB for quality). The first run creates `.venv`, builds `q4_facet`,
and downloads the weights; verified from a clean clone on Linux ROCm gfx1100.

```bash
git clone -b strata-facet https://github.com/sky-is-green/Strata
cd Strata
./strata-setup                 # small, 32K context, stock single-pass
./strata-setup --loop          # optional T=2 loop adapter (thinking requests)
```

`strata-setup` builds the `q4_facet` engine (HIP, `STRATA_GEOMETRY=q4_facet`;
the `q4_lite` shape with 12 active experts) and the CPU `strata-vision` reader,
downloads the released body, `Q4_0_G128` PLE table and F16 mmproj, writes the
40-layer trunk view, native pack and in-file MTP runtime, and starts the
OpenAI/Anthropic-compatible server on port 8080. Use `--size quality` for the
15.00 GB body, `--models-dir DIR` to reuse local files, `--draft-vocab en|cjk`,
`--vision cpu|off`, `--vision-tokens N`, `--engine PATH`, or `--no-start`.

- The fork adds the `q4_facet` top-12 geometry, per-layer
  `expert_used_count` lists (Facet ships 41 x 12), the Facet Q4_0_G128 PLE
  reader, in-file MTP runtime support and the optional loop adapter.
- Setup notes, flags and measurements:
  [`Strata docs/FACET.md`](https://github.com/sky-is-green/Strata/blob/strata-facet/docs/FACET.md).
- Measured on one RX 7900 XT: frozen 32K AIME-30 screen 21/30 with 0 caps
  both stock (29.7 min) and loop T=2 (47.3 min), vs Loom small 20/30 with 4
  caps (109.9 min); long decode 176-192 tok/s stock, 110-111 tok/s loop T=2.
- Vision: released F16 mmproj through the CPU `strata-vision` reader,
  smoke-tested with a red-square image (`red`); full Vision150 remains on the
  Loom backup. Coverage: Linux ROCm gfx1100.

## Loom backup fork and change set

- Repository:
  [sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp)
- Release:
  [`loom-v1.0.1`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1)
  (Linux ROCm gfx1100 and Linux/Windows CPU attached; CUDA/macOS build from the
  tag. Scion stays on
  [`loom-v1.0.0`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0).)
- Branch:
  [`loom-v1.0.1-src`](https://github.com/sky-is-green/loom-llama.cpp/tree/loom-v1.0.1-src)
- Base: RDNA fork r463, upstream `8e821c729`
- Loom type-147 commit:
  [`2e98f28e6`](https://github.com/sky-is-green/loom-llama.cpp/commit/2e98f28e6)
- Release commit:
  [`7da4e564f`](https://github.com/sky-is-green/loom-llama.cpp/commit/7da4e564f)

v1.0.1 is the RDNA3 fork r463 plus the Loom `Q4_0_G128` (type 147) patch, the
separate `--ple` shard, in-file MTP, and the single-GPU default. The v1.0.0
change history below is kept for reference; v1.0.1 does not include the Scion
containers. The v1.0.0 changes:

1. **`n_embd_nextn` split.** The trunk output is 2048 wide; the MTP state is
   8192 wide (`hc_count=4`). The old code used one `n_embd_out` for both. That
   made `/embedding` normalize 8192 floats from a 2048-float pooled buffer
   (the second half was heap garbage) and crashed at 32k context. It also fed
   the wrong width to the MTP graph. The split fixes the embedding endpoint,
   the MTP state input, the cache-check zero state, and the output reorder.
2. **Per-layer `n_expert_used`.** `build_moe_ffn` used a single global count;
   the aggregation already used the per-layer count. Passing the per-layer
   value enables per-layer and per-pass schedules.
3. **`loop.k.weight`.** Optional per-pass expert count read from a loop shard,
   applied to the physical core and the extra pass slots.
4. **MTP + loop guard.** The engine rejects MTP while looping; keep that.

## Build (Loom backup)

The local HIP build passed with the UI disabled; the prebuilt UI download is
also disabled so the build works without network access to the HF bucket. The
CUDA build was smoke-tested on an RTX 4090 (24 GB, arch 89): 16k text
generation and MTP both passed.

The prebuilt
[`loom-v1.0.1`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1)
Linux ROCm and Linux/Windows CPU packages are attached; CUDA/macOS build from
the tag. Build from source only for a custom backend or a newer commit.

HIP:

```bash
cmake -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release \
  -DAMDGPU_TARGETS=gfx1100 -DGGML_HIP_NO_VMM=ON -DGGML_HIP_RCCL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF
cmake --build build-hip -j
```

CUDA (set the arch from `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`):

```bash
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DGGML_CUDA_NCCL=OFF -DLLAMA_CURL=OFF
cmake --build build-cuda -j
```

- `-DLLAMA_USE_PREBUILT_UI=OFF` is required on hosts that cannot reach the HF
  UI bucket; without it the build tries to download `dist.tar.gz` and fails.
- `-DGGML_CUDA_NCCL=OFF` is the single-GPU build; NCCL 2.14 lacks
  `ncclConfig_t.maxCTAs` and the CUDA compile fails with NCCL enabled.
- CPU-only builds use the same UI flags without `GGML_HIP`/`GGML_CUDA`.

## Runtime (Loom backup)

Current llama.cpp has Qwen4 architecture support. This package uses our
`Q4_0_G128` PLE-table type (not in mainline) and the fork's top-k/MTP controls;
the release was validated on this fork. Strata is the default recommended
runtime (above); use Loom for vision, other platforms, or the llama.cpp server.

```bash
./build-hip/bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  -c 16384 -ngl 99 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2
# vision: add --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf
# for A3B speed: --override-kv qwen4exp.expert_used_count=int:8
```

- `--mmproj` loads the 0.90 GB F16 vision tower. Keep it F16; it is not part of
  the ternary or IQ quantization.

- `--ple` loads the separate 10.56 GB table. Keep it on host/SSD; it is not
  GPU-resident.
- The release files are baked at 12 experts/token (A4B). Use
  `--override-kv qwen4exp.expert_used_count=int:8` for the A3B speed point and
  `int:16` for A5B.
- `--spec-type draft-mtp` uses the in-file MTP block. `--spec-draft-n-max 2`
  is the default; n=3 is content-dependent.
- `-fa on` is required for the long-context memory profile.

## Per-layer and per-pass schedules

- Per-layer k is a GGUF metadata array (`qwen4exp.expert_used_count`). The
  engine reads it through `get_key_or_arr`; no runtime flag is needed.
- Per-pass k for looped models is `loop.k.weight` in the loop shard. The loop
  is not part of the Facet release; the support stays for the Scion branch.
- The MTP block is not supported while looping.

## Embedding endpoint

After the change, `/embedding` with `--pooling last` returns clean 2048-wide
vectors at 32k context. Before the change it returned 8192 values (2048 real,
6144 garbage) and segfaulted in `common_embd_normalize` at 32k. The decision
head experiments use this endpoint.
