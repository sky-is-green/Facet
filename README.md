# Facet

Facet is a **quantization-codebook recipe**: a repeatable method for choosing
codecs, per-tensor bit allocations, active-expert counts, table precision, and
packaging from measured capability gates — with the goal of making the
smallest checkpoint possible while measuring capability loss as finely as
possible. It does not treat perplexity as capability.

`Qwen4-35B-A4B` is the first released instance of the recipe, built from
`Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0). The method and decision record are
model-agnostic; the measured tables in this repository are the Qwen4-35B
worked instance. The current deployment constraint is sub-12 GB VRAM and
32 GB host RAM with the PLE table on host/SSD; VRAM/RAM measurement is part of
the build.

**What is in the package:** a quantized body, the full 160M-row n-gram PLE
table as a separate `Q4_0_G128` host/SSD shard (10.56 GB), the official MTP
head, and the full 27-block vision projector. **Total size is the package, not
the body alone.**

## Packages

### Released files (HF `SkyIsNotGreen/Facet-Qwen4-35B-A4B`)

| point | body | + table (10.56 GB) | PPL test 200x512 | HS1000 | AIME-30 | GPQA-198 | mmproj |
|---|---:|---:|---:|---:|---:|---:|---|
| **small** (IQ2_XS / IQ2_S, Q6_K) | 12.85 GB | 23.41 GB | 7.6044 | 80.3% | 20/30 | 160/198 | F16 0.90 GB |
| **quality = D3** (IQ2_S / IQ3_S / IQ3_XXS, Q6_K, Q4_K MTP) | 15.00 GB | 25.56 GB | **7.3003** | **82.2%** | **23/30** | **176/198** | F16 0.90 GB |

**Quality is now D3** (`Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_S-IQ3_XXS.gguf`,
2026-12-29): IQ2_S gate/up on layers 0-19, IQ3_S gate/up on layers 20-39,
IQ3_XXS down, Q6_K shared/dense, Q8_0 hyper-connections and a Q4_K MTP head.
It replaces the previous quality checkpoint at the same 15.00 GB body / 26.46
GB package (4.73 MB smaller), with the same PLE table and F16 projector.
D3 was evaluated on Strata (`q4_facet`, stock single-pass, top-12); the small
values are the frozen Loom strong-gate reference. D3 also measured WinoGrande
73.8%, IFEval 82.81%/86.32% strict/loose (cap-extended), MATH-500-100 98/100,
reasoning100 86/100, Vision150 137/150 (Strata, zero caps), coding25 8/25
language-aware diagnostic and tools100 73/100 state-correct; small's
cap-extended Vision150 is 143/150 and coding/tools diagnostics are 9/25 and
75/100. Full protocol, caveats, and raw evidence are in
[`docs/strong-gate.md`](docs/strong-gate.md) and `results/strong-gate-d3/`.
The previous-quality 2026-12 measurements and ablations are retained as
historical records (see `docs/strong-gate-previous-quality.md`,
`docs/quality-plus.md`).

### 12 GB shrink candidates (evaluated; not yet promoted)

| candidate | body | body + Q8 mmproj | + table total | core change | status |
|---|---:|---:|---:|---|---|
| **small-MTP-Q4K** | 12.427 GB | 13.041 GB | **23.601 GB** | Q4_K MTP, Q8 mmproj; core unchanged | -0.712 GB vs small; not promoted |

The old `quality-MTP-Q4K` candidate is superseded by D3 quality, which already
uses a Q4_K MTP head and the new expert allocation. All candidates keep the
released Q4_G128 table; D3 uses the F16 projector, so its package total is
26.46 GB. Sizes and runtime peaks are in
[`docs/selection.md`](docs/selection.md) §6 and
[`docs/runtime.md`](docs/runtime.md). Released package totals: 24.31 GB
(small) / 26.46 GB (quality = D3) including the F16 projector.

Full findings, paired comparisons against similar quants, and rejected
alternatives are in [`docs/selection.md`](docs/selection.md) and the community
post (`FACET-COMMUNITY-NOTES.md` in the program archive).

## Start here

| document | what it covers |
|---|---|
| [`releases/qwen4-35b-a4b.md`](releases/qwen4-35b-a4b.md) | package-specific page: files, benchmarks, runtime, candidate status |
| [`docs/selection.md`](docs/selection.md) | **the decision record**: how we picked the recipe, top-k, PLE table, quant maps, shrink candidates; all paired comparisons and rejected alternatives |
| [`docs/method.md`](docs/method.md) | exact reproducible export, imatrix, quantize, PLE, MTP, vision, and top-k recipe + candidate builds |
| [`docs/evals.md`](docs/evals.md) | frozen protocols, commands, paired statistics, result summary |
| [`docs/metrics.md`](docs/metrics.md) | what HS/WG/PPL/AIME actually resolve, empirical power/noise, missing measurements and the evaluation ladder |
| [`docs/eval-scope.md`](docs/eval-scope.md) | scoped benchmark portfolio, funnel/budgets, local-vs-fetch assets, and decisions to lock before running |
| [`docs/codebooks.md`](docs/codebooks.md) | Facet vs ISTA GSQ-RCO vs Huawei MACaQ-R codebooks: methods, calibration, evaluations, what to borrow |
| [`docs/strong-gate.md`](docs/strong-gate.md) | current cap-extended, harness-audited strong gate for small and quality (D3); protocol, audit and paired statistics |
| [`docs/research/2026-12-session-report.md`](docs/research/2026-12-session-report.md) | full 2026-12 research report: teacher pass/KL, D3 build and strong gate, small tail20/D1 gates (not promoted) |
| [`docs/overthinking.md`](docs/overthinking.md) | exploratory marker logit-bias results (not default) |
| [`docs/calibration-allocation.md`](docs/calibration-allocation.md) | mixed imatrix, proxy bake-off and group-energy short-test findings |
| [`docs/quality-plus.md`](docs/quality-plus.md) | previous-quality partial precision-headroom ablation (archived; weights scrubbed) |
| [`docs/runtime.md`](docs/runtime.md) | 12 GB / 32 GB serving profiles, cache sweep, context, MTP, vision, warm start |
| [`docs/benchmark-2026-12.md`](docs/benchmark-2026-12.md) | full 2026-12 Tier A / context / NIAH / serving campaign report |
| [`docs/engine.md`](docs/engine.md) | Strata default runtime (setup/build in the fork) and Loom backup fork, change set, build |
| [`docs/hardware.md`](docs/hardware.md) | measured hardware envelope |
| [`recipes/`](recipes) | tensor-type maps for small and D3 quality |
| [`eval/`](eval) | frozen reasoning/coding/tools/vision sets and graders |
| [`results/`](results) | raw AIME/vision JSONL, PPL/HS logs, MTP benches, 2026-12 cells, summary tables |
| [`scripts/`](scripts) | GGUF helpers, `qwen4-hard-eval.py`, `vision150_eval.py`, `spec_bench.sh` |

## Quick start (Strata, recommended)

Requirements: Linux x86-64 with AMD ROCm (`hipconfig`, `rocminfo`), Python
3.10+ with `venv`, CMake, Ninja, curl, and about 40 GB free disk for the small
point (~45 GB for quality). No prebuilt engine, virtualenv, or model files are
needed; the first run creates `.venv`, builds `q4_facet`, and downloads the
weights.

```bash
git clone -b strata-facet https://github.com/sky-is-green/Strata
cd Strata
./strata-setup                 # small point, 32K context, stock single-pass
./strata-setup --expert-cache 5376   # 12 GB card profile (~10.4 GiB VRAM at 32K)
./strata-setup --loop          # optional T=2 loop adapter (thinking requests)
```

`strata-setup` builds the `q4_facet` engine and CPU `strata-vision` reader,
downloads the released small body, Q4_0_G128 table and F16 mmproj, prepares
the pack and in-file MTP runtime, and serves the OpenAI/Anthropic-compatible
API on `http://127.0.0.1:8080`. Pass `--size quality` for the 15.00 GB body,
`--models-dir DIR` to reuse downloaded files, `--expert-cache 5376` for the
measured 12 GB-card profile, `--vision off` for text only, or `--no-start` to
prepare only. Setup notes and measurements are in
[`Strata docs/FACET.md`](https://github.com/sky-is-green/Strata/blob/strata-facet/docs/FACET.md).

Strata is the recommended engine: on one RX 7900 XT, the frozen 32K AIME-30
screen scored 21/30 with 0 caps for small stock (29.7 min) and **23/30 with 0
caps for D3 quality** (27.3 min), against 20/30 with 4 caps in 109.9 min for
Loom small. Small also ran loop T=2 at 21/30 in 47.3 min. D3 quality completed
the full strong gate on Strata (including Vision150 137/150 through the CPU
`strata-vision` reader); the small Vision150 reference remains Loom. Long
decode was 176-192 tok/s stock and 110-111 tok/s with loop T=2. With
`--kv-grow` and no host K/V streaming, single-card context scaling reached an
891,312-token prompt at 1M (`--kv q4_0`) with 1,635 tok/s prefill and 39.0
tok/s decode in ~16.5 GiB VRAM; int8 KV held 2.4-2.9k tok/s prefill through
512K (see [`docs/runtime.md`](docs/runtime.md)).

### 12 GB VRAM profile (Strata, recommended)

On a 12 GB card, cap the resident expert cache. The PLE table stays on
host/SSD and experts outside the cache are computed by the CPU miss pool from
the `--mmap-experts` mapping:

```bash
./strata-setup --expert-cache 5376
```

Measured on the 20 GB RX 7900 XT by capping the cache with the same engine and
config: `--expert-cache 5376` uses **10650 MiB (10.40 GiB)** VRAM at 32K int8
KV (9830 MiB free; ~1.6 GiB headroom on a 12 GiB card), gets **1835 tok/s**
prefill on a 4K prompt and **92.6 tok/s** long-prompt decode (46 generated
tokens). The 6144-slot variant uses 11.07 GiB and decodes at 91.6 tok/s. Host
VmHWM during a 16K-context request is ~11.3 GiB with `--mmap-experts`. Details
and the cache sweep are in
[`Strata docs/FACET.md`](https://github.com/sky-is-green/Strata/blob/strata-facet/docs/FACET.md).

### Loom backup (llama.cpp)

Use [Loom v1.0.1](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1)
when you need vision, another platform, or the llama.cpp server. It adds the
Q4_G128 PLE type and in-file MTP; stock llama.cpp lacks them.

```bash
./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf --image-min-tokens 1024 \
  -c 16384 -np 1 -ngl 99 -fa on --jinja \
  -ctk f16 -ctv f16 --spec-type draft-mtp --spec-draft-n-max 2
```

Add `--override-kv qwen4exp.expert_used_count=int:8` only on scalar-metadata
files; the released A4B bodies use a per-layer metadata array (bake/patch it
for top-k A/B). Build and runtime notes are in
[`docs/method.md`](docs/method.md), [`docs/engine.md`](docs/engine.md), and
[`docs/runtime.md`](docs/runtime.md).

## Repository layout

- `releases/` - package pages.
- `docs/selection.md` - how packages were chosen (selection record).
- `docs/method.md` - exact export, imatrix, tensor maps, PLE, MTP, vision, top-k recipe.
- `docs/evals.md` - protocols, commands, result tables.
- `docs/metrics.md` - measurement quality, gaps, evaluation ladder.
- `docs/eval-scope.md` - benchmark portfolio scoping for quantization damage.
- `docs/codebooks.md` - comparison with ISTA GSQ-RCO and Huawei MACaQ-R.
- `docs/runtime.md` - Loom backup 12 GB serving profiles and runtime evidence;
  Strata setup lives in the fork's `docs/FACET.md`.
- `docs/strong-gate.md` - current D3 quality + small cap-extended capability gate and audit (previous quality archived at `docs/strong-gate-previous-quality.md`).
- `docs/overthinking.md` - marker logit-bias exploratory results.
- `docs/calibration-allocation.md` - calibration/proxy/allocation findings.
- `docs/quality-plus.md` - previous-quality partial precision-headroom ablation (archived; weights scrubbed).
- `docs/benchmark-2026-12.md` - 2026-12 campaign report.
- `docs/research/` - quantization allocation literature memo.
- `docs/engine.md` - Strata default runtime setup and Loom backup fork, change set, build.
- `docs/hardware.md` - 20 GB GPU / 30-32 GB host envelope.
- `recipes/` - tensor-type maps.
- `eval/` - frozen reasoning/coding/tools/vision sets and graders.
- `scripts/` - export/splice/quantize/eval helpers; `scripts/strong-gate/`,
  `scripts/strong-gate-d3/`, `scripts/small-refresh-2026-12/` and
  `scripts/calibration-allocation/` hold the campaign runners.
- `results/` - raw evidence and summary tables; `results/strong-gate-d3/`
  holds the current D3 quality Strata strong-gate evidence,
  `results/small-refresh-2026-12/` the unpromoted small-candidate gates,
  `results/strong-gate/` the archived previous-quality strong gate, and
  `results/calibration-allocation/` the calibration evidence.

## Status and links

Apache-2.0. The released model files and model card live on Hugging Face; this
repository is the method, evaluation, and benchmark record.

- HF package:
  [SkyIsNotGreen/Facet-Qwen4-35B-A4B](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B)
- Default engine:
  [sky-is-green/Strata](https://github.com/sky-is-green/Strata/tree/strata-facet)
  (`strata-facet` branch: `q4_facet` geometry, `./strata-setup`, Linux ROCm
  gfx1100 verified).
- Backup engine:
  [sky-is-green/loom-llama.cpp](https://github.com/sky-is-green/loom-llama.cpp)
  ([loom-v1.0.1](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1):
  Linux ROCm gfx1100 and Linux/Windows CPU attached; CUDA/macOS build from the
  tag. Scion stays on [loom-v1.0.0](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0).)
- Older 2026-12 campaign measurements remain in
  [`docs/benchmark-2026-12.md`](docs/benchmark-2026-12.md); the open gaps are
  listed in its §8 and inherited by [`docs/evals.md`](docs/evals.md).
