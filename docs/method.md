# Method

This is the exact recipe for the two Facet points. Paths are placeholders:
`<engine>` is a
[`loom-llama.cpp`](https://github.com/sky-is-green/loom-llama.cpp) checkout,
`<scion>` is a checkout of the public
[`sky-is-green/scion`](https://github.com/sky-is-green/scion) repository,
`<work>` is a scratch directory.

## 0. Base and tools

- Base weights: `Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0).
- Exporter: `<scion>/qwen 3.8/moe/qwen4exp_export.py`.
- Engine:
  [sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp),
  branch
  [`mtp/qwen4-35b`](https://github.com/sky-is-green/loom-llama.cpp/tree/mtp/qwen4-35b)
  (the Facet change set is included in
  [`d74cdfa06`](https://github.com/sky-is-green/loom-llama.cpp/commit/d74cdfa06)
  and the
  [`loom-v1.0.0`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0)
  release; see [`docs/engine.md`](engine.md)).
- The exporter needs the full PLE table shards in the model directory.

## 1. F16 body and the PLE donor

Export the 40-layer body without PLE small tensors, and a full PLE package for
the small tensors and the table:

```bash
# body used for quantization
python <scion>/qwen4exp_export.py \
  --model-dir <work>/Qwen4-35B-A3B-FP8 \
  --layers 40 --experts f16 --body f16 --ple none \
  --out <work>/f16-body.gguf

# PLE donor: small PLE tensors + the full Q4_G128 table
python <scion>/qwen4exp_export.py \
  --model-dir <work>/Qwen4-35B-A3B-FP8 \
  --layers 40 --experts f16 --body f16 --ple q4_0_g128 \
  --out <work>/f16-ple-full.gguf
```

Do not pass `--mtp` for the release body. The official MTP head is spliced in
step 5; the exporter's own `--mtp` block is for slice tests.

## 2. Imatrix (optional)

```bash
<engine>/build-hip/bin/llama-imatrix \
  -m <work>/f16-body.gguf \
  -f <work>/corpora/wikitext2-train.txt \
  -c 512 -b 512 --chunks 256 \
  -o <work>/imatrix.gguf
```

The 256-chunk imatrix was neutral in our tests (-0.017 PPL). The flag is kept
for reproducibility; the maps are the real lever.

## 3. Quantize the body

The maps in `recipes/` are 240 lines: 40 layers x (gate/up/down experts plus
gate/up/down shared expert). The base type `q6_k` covers attention, dense
layers, and norms. The router stays F16; token and head are Q5_K.

Quality point (IQ2_S gate/up, IQ3_XXS down):

```bash
<engine>/build-hip/bin/llama-quantize \
  --imatrix <work>/imatrix.gguf \
  --tensor-type-file recipes/iq-tensor-types.txt \
  --tensor-type ffn_gate_inp=f16 \
  --token-embedding-type q5_k \
  --output-tensor-type q5_k \
  <work>/f16-body.gguf <work>/body-iq2s-iq3xxs.gguf q6_k
```

Small point (IQ2_XS gate/up, IQ2_S down):

```bash
<engine>/build-hip/bin/llama-quantize \
  --imatrix <work>/imatrix.gguf \
  --tensor-type-file recipes/squeeze-iq2xs-iq2s-types.txt \
  --tensor-type ffn_gate_inp=f16 \
  --token-embedding-type q5_k \
  --output-tensor-type q5_k \
  <work>/f16-body.gguf <work>/body-iq2xs-iq2s.gguf q6_k
```

## 4. PLE small tensors and the table shard

The quantized body lacks the six small PLE tensors. Splice them from the donor,
then extract the full table as a separate shard:

```bash
python scripts/add_ple_small.py \
  --base <work>/body-iq2s-iq3xxs.gguf \
  --donor <work>/f16-ple-full.gguf \
  --out <work>/body-ple.gguf

python scripts/extract_ple_shard.py \
  --src <work>/f16-ple-full.gguf \
  --out <work>/table-q4g128.gguf
```

The table is the full 160,003,584 x 128 n-gram table at Q4_G128 (10.56 GB). It
is not pruned; keep it on host/SSD and load it with `--ple`.

## 5. MTP head

The release head is the official Qwen4 2026-12-08 MTP head, re-exported at F16
(or Q8_0 for the small point). The base body is the split hc layout, so use
`fuse_mtp_head.py`:

```bash
python scripts/fuse_mtp_head.py \
  --base <work>/body-ple.gguf \
  --head <work>/mtp-official-f16.gguf \
  --meta-donor <work>/reference-41-block.gguf \
  --out <work>/body-mtp-f16.gguf \
  --qtype f16

# small point
python scripts/fuse_mtp_head.py ... --out <work>/body-mtp-q8.gguf --qtype q8_0
```

The tool appends the 32 `blk.40.*` tensors, sets `block_count=41` and
`nextn_predict_layers=1`, and extends per-layer metadata from the donor
(`compress_ratios` gets the MTP entry, 4). For the older fused hc layout, use
`splice_mtp_fused.py` instead.

The official head is strongly quantization-sensitive: F16 0.686 acceptance at
top-8 (0.652 at the baked top-12), Q8_0 0.585 on the quality body. On the small
body the ordering flips within
noise (Q8 0.575 vs F16 0.543 at top-8), so Q8 is the size choice there.

## 5b. Vision projector

The vision tower is a separate F16 mmproj shard. Export it from a model
directory whose index retains `model.visual.*`; do not slice the 27-block
tower.

```bash
python <engine>/convert_hf_to_gguf.py <work>/Qwen4-35B-A3B-FP8 \
  --mmproj --outtype f16 \
  --outfile <work>/mmproj-qwen4-35b-f16.gguf
```

The result is 858 MB and is shared by both points. It is not part of the
ternary or IQ quantization. Test it with `llama-mtmd-cli` on one real image
before the vision150 run.

## 6. Top-k and per-layer k

The release GGUF metadata is baked at 12 experts/token (A4B). The runtime
override is still useful for A/B runs:

```bash
--override-kv qwen4exp.expert_used_count=int:8    # A3B speed
--override-kv qwen4exp.expert_used_count=int:16   # A5B
```

A per-layer schedule is baked into the metadata with `set_layer_k.py`. The
efficiency variant used 8 experts on the first 20 layers and 16 on the last 20:

```bash
python scripts/set_layer_k.py \
  --base <work>/body-mtp-f16.gguf \
  --out <work>/body-mtp-f16-k8-16.gguf \
  --k 8:20,16:21        # 41 blocks: 20 early + 20 late + MTP
```

The release bodies use a uniform array (`--k 12:41`) to bake the A4B default;
`--name` also replaces the stale `general.name` string. The per-layer 8/16
point measured PPL 8.5844 (small) and 8.3840
(quality) but AIME 18/30, so it is not the release default.

## 7. Release mixes

| group | quality | small |
|---|---|---|
| routed experts | IQ2_S gate/up, IQ3_XXS down | IQ2_XS gate/up, IQ2_S down |
| shared expert | Q8_0 | Q8_0 |
| router | F16 | F16 |
| attention/dense | Q6_K | Q6_K |
| token embd / head | Q5_K | Q5_K |
| MTP | F16 | Q8_0 |
| PLE table | Q4_G128 (full) | Q4_G128 (full) |
| vision mmproj | F16 (27 blocks, 858 MB) | F16 (27 blocks, 858 MB) |

## 8. Verify

- Body sizes: 15.00 GB (quality), 12.85 GB (small), 10.56 GB table, 0.90 GB
  mmproj.
- `llama-perplexity` 20x512 smoke, then 200x512.
- `llama-server` with `--ple`, baked top-12, and `--spec-type draft-mtp`.
- `llama-mtmd-cli` with `--mmproj` on one real image, then vision150.
- SHA256 sums in the HF repo.
