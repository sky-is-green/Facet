# Engine patch

Base:
[sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp),
branch
[`mtp/qwen4-35b`](https://github.com/sky-is-green/loom-llama.cpp/tree/mtp/qwen4-35b),
commit
[`41be8af16`](https://github.com/sky-is-green/loom-llama.cpp/commit/41be8af16).
The patch is included in commit
[`d74cdfa06`](https://github.com/sky-is-green/loom-llama.cpp/commit/d74cdfa06)
and the
[`loom-v1.0.0`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0)
release; use the prebuilt release or the branch. The patch file is retained for
provenance and for building older commits.

Apply to an older commit:

```bash
git checkout mtp/qwen4-35b
git apply patches/engine-facet.patch
```

The patch contains:

- `n_embd_nextn` split from `n_embd_out`: the trunk output is 2048 wide, the
  MTP state is 8192 wide. This fixes `/embedding` (it used to read 8192 floats
  from a 2048-float pooled buffer) and the MTP draft input width.
- Per-layer `n_expert_used` in `build_moe_ffn`: the graph now uses the layer's
  count instead of a single global count. This enables per-pass and per-layer
  expert schedules.
- `loop.k.weight`: optional per-pass expert count in a loop shard.
- The zero-state width for the MTP cache check.
