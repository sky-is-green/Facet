# Method

This is the exact build recipe for the first worked instance of the general
Facet quantization-codebook recipe (`Qwen4-35B-A4B`) and its smaller
candidates. The codebook choices are made by measured capability gates, not
by model-specific constants; the decisions and rejected alternatives are in
[`selection.md`](selection.md).

Paths are placeholders: `<engine>` is a
[`loom-llama.cpp`](https://github.com/sky-is-green/loom-llama.cpp) checkout
(used here for export/quantization tooling; the default runtime for the
released files is Strata's `strata-facet` fork, setup in
[`engine.md`](engine.md)), `<scion>` is a checkout of the public
[`sky-is-green/scion`](https://github.com/sky-is-green/scion) repository,
`<work>` is a scratch/imatrix directory.

## 0. Base and tools

- Base weights: `Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0).
- Exporter: `<scion>/qwen 3.8/moe/qwen4exp_export.py`.
- Quantization/build engine (Loom backup toolchain):
  [sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp),
  tag [`loom-v1.0.1`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1)
  (Facet/RDNA3; see [`engine.md`](engine.md)). The default runtime for the
  released files is Strata's `strata-facet` fork (`./strata-setup`).
- The exporter needs the full PLE table shards in the model directory.
- One base checkpoint, two names: the base model runs **top-8** experts natively
  (A3B); Facet bakes **top-12** into the GGUF metadata and calls that A4B. No
  extra weights are stored.

## 1. F16 body and the PLE donor

Export the 40-layer body without PLE small tensors, and a full PLE package for
the small tensors and the table:

```bash
# body used for quantization
python <scion>/qwen 3.8/moe/qwen4exp_export.py \
  --model-dir <work>/Qwen4-35B-A3B-FP8 \
  --layers 40 --experts f16 --body f16 --ple none \
  --out <work>/f16-body.gguf

# PLE donor: small PLE tensors + the full Q4_G128 table
python <scion>/qwen 3.8/moe/qwen4exp_export.py \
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

The legacy 256-chunk WikiText-2 imatrix was neutral (-0.017 PPL) and is kept
for reproducing previous builds. **D3 quality uses a teacher-activation
imatrix**: the FP8 base was exported to a 40-layer F16 body
(`qwen4exp_export.py --experts f16 --body f16 --ple none`), then a layer-wise
streaming pass over 256 calibration windows (131,072 tokens) from the
160,073-token eval-disjoint mixed corpus produced
`data/imatrix-teacher.gguf` (712 entries) plus held-out teacher logits for the
KL pre-gate. The teacher pass uses float32 RoPE inverse frequencies and the
released Q4_G128 PLE table; calibration and evaluation text are disjoint. The
**tensor-type maps plus this imatrix** produce D3 (teacher KL 0.070220/top-1
90.81%, versus 0.106834 for previous quality on the 32-window slice). The
teacher/quantize/eval scripts are archived under `scripts/d3-quality/` and
`scripts/strong-gate-d3/`; the local intermediate archives are under
`work/facet-capability/` (`data/imatrix-teacher.gguf`, `calib/`).

## 3. Quantize the body

The maps in `recipes/` are 240 lines: 40 layers x (gate/up/down routed experts
plus gate/up/down shared experts). The base type `q6_k` covers attention, dense
layers, SSM, and norms. The router stays F16 (`--tensor-type ffn_gate_inp=f16`);
token embedding and output head are Q5_K.

### Released quality point = D3 (IQ2_S early / IQ3_S late gate+up, IQ3_XXS down, Q6_K shared)

`recipes/iq-tensor-types.txt` is the D3 map: layers 0-19 use IQ2_S gate/up,
layers 20-39 use IQ3_S gate/up, all 40 layers use IQ3_XXS down, and shared
experts are Q6_K. Dense/attention/SSM are Q6_K; the current quantizer keeps a
Q8_0 floor on hyper-connection projections (Q8_0 vs Q6_K in previous quality;
+82 MB), router F16, embedding/head Q5_K. Use the teacher imatrix:

```bash
<engine>/build-hip/bin/llama-quantize \
  --imatrix <work>/imatrix-teacher.gguf \
  --tensor-type-file recipes/iq-tensor-types.txt \
  --tensor-type ffn_gate_inp=f16 \
  --token-embedding-type q5_k --output-tensor-type q5_k \
  <work>/f16-body.gguf <work>/body-quality-d3.gguf q6_k
```

The resulting quality core is 14,510,429,472 B; with the pure Q4_K MTP head
(19 Q4_K, 4 F16, 9 F32) the body is 14,996,171,104 B, 4,734,976 B smaller than
previous quality plus F16 MTP. The previous-quality recipe remains in git
history; its strong-gate results are in
`docs/strong-gate-previous-quality.md`.

### Released small point (IQ2_XS gate/up, IQ2_S down)

```bash
<engine>/build-hip/bin/llama-quantize \
  --imatrix <work>/imatrix.gguf \
  --tensor-type-file recipes/squeeze-iq2xs-iq2s-types.txt \
  --tensor-type ffn_gate_inp=f16 \
  --token-embedding-type q5_k --output-tensor-type q5_k \
  <work>/f16-body.gguf <work>/body-small.gguf q6_k
```

## 4. PLE small tensors and the table shard

The quantized body lacks the six small PLE tensors. Splice them from the donor,
then extract the full table as a separate shard:

```bash
python scripts/add_ple_small.py \
  --base <work>/body-small.gguf \
  --donor <work>/f16-ple-full.gguf \
  --out <work>/body-ple.gguf

python scripts/extract_ple_shard.py \
  --src <work>/f16-ple-full.gguf \
  --out <work>/table-q4g128.gguf
```

The table is the full 160,003,584 x 128 n-gram table at Q4_G128 (10.56 GB).
It is not pruned; keep it on host/SSD and load it with `--ple`.

## 5. MTP head and vision projector

### MTP head

The release uses the official Qwen4 2026-12-08 MTP head, re-exported as a
32-tensor F16 head. The base body is the split `hc` layout, so fuse with
`fuse_mtp_head.py`:

```bash
# released small: Q8_0 head
python scripts/fuse_mtp_head.py \
  --base <work>/body-ple.gguf \
  --head <work>/mtp-official-f16.gguf \
  --meta-donor <work>/reference-41-block.gguf \
  --out <work>/body-mtp-q8.gguf \
  --qtype q8_0

# released quality = D3: Q4_K head (see pure-Q4_K recipe below)
python scripts/fuse_mtp_head.py ... --head <work>/mtp-head-q4k.gguf \
  --out <work>/body-mtp-q4k.gguf --qtype f16
```

The tool appends the 32 `blk.40.*` tensors, sets `block_count=41` and
`nextn_predict_layers=1`, and extends per-layer metadata from the donor
(`compress_ratios` gets the MTP entry, 4). For the older fused hc layout, use
`splice_mtp_fused.py` instead.

**Q4_K MTP head (D3 quality and small-MTP-Q4K candidate).** Extract the 32
`blk.40.*` tensors into a metadata-complete head-only GGUF (our build used the
campaign `gguf_edit.py extract` helper with the previous-quality release body
as template; the archived equivalent is `scripts/d3-quality/extract_mtp.py`),
quantize it with `llama-quantize`, then fuse the already-quantized head (pass
`--qtype f16` so `fuse_mtp_head.py` copies the Q4_K payloads instead of
requantizing):

```bash
<engine>/build-hip/bin/llama-quantize <work>/mtp-head-f16.gguf <work>/mtp-head-q4k.gguf Q4_K

python scripts/fuse_mtp_head.py \
  --base <work>/body-ple.gguf \
  --head <work>/mtp-head-q4k.gguf \
  --meta-donor <work>/reference-41-block.gguf \
  --out <work>/body-mtp-q4k.gguf --qtype f16
```

The quantized head has 19 Q4_K tensors (the 2-D projections), 4 F16 tensors
(already small/not block-quantized) and 9 F32 norms, 485,741,632 B in D3's
body. On the fixed 512-token spec prompt n=2, Q4_K acceptance was 0.567 on
the small body and 0.609 on the previous quality body vs 0.5625 / 0.6256 for
Q8/F16 baselines, within noise; D3 uses this head in-body (its Strata
strong-gate run used MTP `--spec 8` successfully). Q3_K and Q2_K were
rejected (acceptance 0.548 and 0.453).

### Vision projector

The vision tower is a separate full 27-block mmproj shard. Export it from a
model directory whose index retains `model.visual.*`; do not slice the tower.

```bash
python <engine>/convert_hf_to_gguf.py <work>/Qwen4-35B-A3B-FP8 \
  --mmproj --outtype f16 --outfile <work>/mmproj-f16.gguf

# candidate Q8_0 projector (0.614 GB vs 0.899 GB F16)
<engine>/build-hip/bin/llama-quantize <work>/mmproj-f16.gguf <work>/mmproj-q8_0.gguf Q8_0
```

The Q8_0 projector keeps 83 linear tensors Q8_0, 224 F32 tensors and 27 F16
`v.blk.*.ffn_down.weight` tensors (row length 4304 is not a multiple of the
Q8_0 block). Paired 30-item vision slice: 28/30 for both F16 and Q8_0; see
[`selection.md`](selection.md) §6.

## 6. Top-k and per-layer k

The release GGUF metadata is baked at **12 experts/token** (A4B). The runtime
override works on scalar-metadata GGUFs; our release files use a per-layer
array, so a scalar `--override-kv` is ignored. Bake the array with
`set_layer_k.py` or patch the metadata for A/B runs:

```bash
python scripts/set_layer_k.py \
  --base <work>/body-mtp.gguf \
  --out <work>/body-mtp-k12.gguf \
  --k 12:41 \
  --name "Facet-Qwen4-35B-A4B ..."
```

A per-layer schedule is baked the same way; the efficiency variant used 8
experts on the first 20 layers and 16 on the last 20:

```bash
python scripts/set_layer_k.py \
  --base <work>/body-mtp-f16.gguf \
  --out <work>/body-mtp-f16-k8-16.gguf \
  --k 8:20,16:21
```

The per-layer 8/16 point measured PPL 8.5844 (small) and 8.3840 (previous
quality) at the same average expert count, but AIME 18/30 vs 20/30 on small,
so it is an efficiency option, not the default. Top-12 is the capability
choice; top-8 and top-16 were measured and rejected as default (see
[`selection.md`](selection.md) §2). D3 keeps top-12.

## 7. Release and candidate mixes

Released points:

| group | D3 quality | small |
|---|---|---|
| routed experts | IQ2_S gate/up (layers 0-19), IQ3_S gate/up (layers 20-39), IQ3_XXS down | IQ2_XS gate/up, IQ2_S down |
| shared expert | Q6_K | Q8_0 |
| router | F16 | F16 |
| attention/dense/SSM | Q6_K | Q6_K |
| hyper-connections | Q8_0 | Q6_K |
| token embd / head | Q5_K | Q5_K |
| MTP | Q4_K | Q8_0 |
| PLE table | Q4_G128 (full, 10.56 GB) | Q4_G128 (full, 10.56 GB) |
| vision mmproj | F16 27 blocks (0.90 GB) | F16 27 blocks (0.90 GB) |

Candidate (same table; Q8_0 projector; MTP Q4_K):

| candidate | routed experts | body GB | body+mmproj | + table | status |
|---|---|---:|---:|---:|---|
| **small-MTP-Q4K** | small mix, Q4_K MTP | 12.427 | 13.041 | 23.601 GB | zero-core-change shrink; not promoted |

The old `quality-MTP-Q4K` candidate is superseded by D3 quality (which already
has Q4_K MTP and the new expert allocation). Released file sizes: small
12.854 GB, D3 quality 14.996 GB (15.00 GB), table 10.560 GB, F16 mmproj
0.899 GB. Package totals: 24.31 GB small / 26.46 GB quality (including table +
projector).

## 8. Verify

- Body sizes: 14.996 GB (D3 quality; 14,996,171,104 B), 12.854 GB (small),
  12.427 GB (small-MTP-Q4K); table 10.560 GB; mmproj 0.899 GB F16 / 0.614 GB
  Q8_0. D3 package: 26,455,691,616 B (26.46 GB).
- `llama-perplexity` 20x512 smoke, then 200x512 confirm. Use the same frozen
  corpora as [`evals.md`](evals.md).
- `llama-server` with `--ple`, baked top-12, and
  `--spec-type draft-mtp --spec-draft-n-max 2`; validate the 12 GB profile in
  [`runtime.md`](runtime.md).
- `llama-mtmd-cli` or `llama-server --mmproj` on one real image, then
  Vision150. Use `--image-min-tokens 1024`.
- SHA256 sums for the released files are published on HF; candidate files are
  in the working candidate directory.

## 9. Release provenance

- Released files: `Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf`,
  `Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_S-IQ3_XXS.gguf` (D3 quality,
  sha256 `79086648cd68a961d9bb86942edaa26195415c467481ad14a7abfecc3624430f`),
  `Facet-Qwen4-35B-A4B-table-PLE.gguf`,
  `Facet-Qwen4-35B-A4B-mmproj-F16.gguf` (HF `SkyIsNotGreen/Facet-Qwen4-35B-A4B`).
- The previous quality file (`...quality-IQ2_S-IQ3_XXS.gguf`) is superseded
  by D3; its recipe is in git history, its strong-gate audit is in
  [`strong-gate-previous-quality.md`](strong-gate-previous-quality.md), and
  raw evidence is under `results/strong-gate/`.
- The small-MTP-Q4K candidate remains unpromoted; `quality-MTP-Q4K` is
  superseded by D3. See [`selection.md`](selection.md) §8 for status.
