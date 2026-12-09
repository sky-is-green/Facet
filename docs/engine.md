# Engine

## Fork and patch

- Repository: https://github.com/sky-is-green/scion-llama.cpp
- Branch: `mtp/qwen4-35b`
- Base commit: `41be8af16` (`qwen4exp: dump target h_nextn for MTP training`)
- Patch: `patches/engine-facet.patch`

The patch is required for the Facet release:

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

## Build (HIP)

```bash
git clone https://github.com/sky-is-green/scion-llama.cpp
cd scion-llama.cpp
git checkout mtp/qwen4-35b
git apply ../Facet-Qwen4-35B-A4B/patches/engine-facet.patch

cmake -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j
```

Set `AMDGPU_TARGETS` if the build needs it. The local build used
`build-hip-qwen4`; any build directory works.

## Runtime

The Qwen4 architecture is not in mainline llama.cpp. Use the fork.

```bash
./build-hip/bin/llama-server \
  -m Facet-Qwen4-35B-A4B-IQ2XS-IQ2S-Q6-PLE-MTP-Q8.gguf \
  --ple Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf \
  -c 16384 -ngl 99 -fa on \
  --override-kv qwen4exp.expert_used_count=int:12 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

- `--ple` loads the separate 10.56 GB table. Keep it on host/SSD; it is not
  GPU-resident.
- `--override-kv qwen4exp.expert_used_count=int:12` is the A4B default. The
  file metadata is the base top-8; omit the override for A3B, use `int:16`
  for A5B.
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

After the patch, `/embedding` with `--pooling last` returns clean 2048-wide
vectors at 32k context. Before the patch it returned 8192 values (2048 real,
6144 garbage) and segfaulted in `common_embd_normalize` at 32k. The decision
head experiments use this endpoint.
