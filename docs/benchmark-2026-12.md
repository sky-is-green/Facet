# Facet Qwen4 35B A4B — benchmark report

**Date:** 2026-12-10  
**Model:** `Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf` (12.85 GB)  
**Engine:** Loom v1.0.1, tag `loom-v1.0.1`, commit `7da4e564f`  
**Hardware:** 2 x RX 7900 XT 20 GB (gfx1100), ROCm 7.17.0, 30 GB host RAM  
**Convention:** single-GPU runs use `HIP_VISIBLE_DEVICES=1`; dual-GPU runs use
`--device ROCm0,ROCm1 --split-mode layer`.

> **Historical report (2026-12-10..23):** this covers the small point and the
> then-current (previous) quality point. On 2026-12-29 **D3 replaced the
> quality checkpoint** and its strong gate is in
> [`strong-gate.md`](strong-gate.md); `quality` references below are the
> previous quality body archived in git history and
> [`strong-gate-previous-quality.md`](strong-gate-previous-quality.md).

---

## 1. Executive summary

- Short-context quality is intact: HellaSwag 80.3%, WinoGrande 74.3%,
  ARC-C 95.05%, ARC-E 96.97%, GSM8K 93.25% (400), IFEval 79.3% strict,
  HumanEval 75.61%, MBPP 50.5% (200), AIME-30 19/30 with 32k extension.
- Single-card working context: **256k f16**, **512k q8_0/q4_0**, and **1M q4_0**
  only with `-b 128 -ub 32` (307 tok/s prefill, ~45 min).
- Two-card 1M is real: **q8_0 is comfortable** (14.3/14.1 GB, 2109 tok/s
  prefill, 24.8 tok/s decode); f16 fits but has almost no headroom.
- Single-needle and 3-needle NIAH are **perfect** through 256k and at 1M q8.
  Retrieval is not the failure mode on this model; the practical limits are
  memory and prefill time.
- MTP n=2 roughly doubles short decode: 147.2 vs 70.3 tok/s at 16k.

---

## 2. Short-context quality (Tier A)

| task | protocol | n | score |
|---|---|---:|---:|
| wikitext-2 PPL | 200 x 512, f16 KV | 200 | **8.6627 ± 0.1066** |
| HellaSwag | 0-shot, raw loglikelihood | 1000 | **80.3%** [77.7, 82.6] |
| WinoGrande | 0-shot, raw loglikelihood | 1000 | **74.3% ± 1.4** |
| ARC-Challenge | 0-shot chat, letter answer | 1172 | **95.05% ± 0.63** |
| ARC-Easy | 0-shot chat, letter answer | 2376 | **96.97% ± 0.35** |
| GSM8K | 5-shot chat, thinking high | 400 | **93.25% ± 1.26** |
| IFEval | 0-shot chat, thinking off | 541 | **79.3% strict / 82.4% loose** |
| HumanEval | 0-shot chat, body-only, thinking off | 164 | **75.61% ± 3.36** pass@1 |
| MBPP | 3-shot chat, thinking off | 200 | **50.5% ± 3.5** pass@1 |
| AIME-30 | thinking high, temp 1.0 | 30 | **15/30** at 16k; **19/30** with capped items extended to 32k |

Notes:
- PPL baseline was 8.6939; the new run is 0.36% lower, within run variance.
- HellaSwag baseline was 80.7%; the 1000-item result is within its interval.
- AIME: 12 items hit the 16k cap; 4 of those solve at 32k, 7 still cap at 32k.
  The release baseline was 20/30 with 8 cap hits.
- HumanEval uses a body-only prompt plus a filter that repairs the first-line
  indentation lost by the chat template. The stock prompt scored 0 because the
  model repeated the signature and the `\ndef` stop sequence cut it.
- MBPP uses the stock 3-shot `[BEGIN]/[DONE]` prompt; 200 of 500 test items.

---

## 3. Context-fit sweep

Method: load at `-c LEN`, send a prompt of ~85% of the context, generate 16
tokens, temperature 0, `-np 1`.

### Single GPU

| ctx | KV | prefill tok/s | decode tok/s | VRAM | result |
|---:|---|---:|---:|---:|---|
| 16k | f16 | 2069 | 70.3 | 12.1 GB | ok |
| 32k | f16 | 2105 | 58.7 | 12.5 GB | ok |
| 64k | f16 | 2064 | 70.8 | 13.3 GB | ok |
| 128k | f16 | 1977 | 49.9 | 14.8 GB | ok |
| 256k | f16 | 1824 | 42.7 | 18.0 GB | ok |
| 128k | q8_0 | 2010 | 52.4 | 13.5 GB | ok |
| 256k | q8_0 | 1857 | 46.8 | 15.3 GB | ok |
| 512k | q8_0 | 1611 | 44.7 | 19.0 GB | ok, near limit |
| 256k | q4_0 | 1854 | 45.9 | 13.9 GB | ok |
| 512k | q4_0 | 1608 | 44.3 | 16.1 GB | ok |
| 1M | q4_0 | — | — | 20.4 GB | default batch: prefill OOM |
| 1M | q4_0 | 307 | 34.2 | 20.4 GB | **ok with `-b 128 -ub 32`** |

### Dual GPU

| ctx | KV | prefill tok/s | decode tok/s | VRAM 0/1 | result |
|---:|---|---:|---:|---:|---|
| 512k | f16 | 2647 | 31.8 | 14.3 / 12.8 GB | ok |
| 1M | f16 | 1491 | 21.9 | 20.4 / 19.4 GB | ok, very tight |
| 1M | q8_0 | 2109 | 24.8 | 14.3 / 14.1 GB | ok, comfortable |

![decode](../results/2026-12/decode-vs-context.png)

![prefill](../results/2026-12/prefill-vs-context.png)

Failure modes:
- 1M q4 single-card with the default batch aborts in the HIP compute path
  (`ggml_cuda_error`) after loading at 20.4 GB. Reducing `-b/-ub` removes the
  compute-buffer pressure and the same context works.
- Dual-GPU `--device 0,1` is invalid in this build; use `ROCm0,ROCm1`.

---

## 4. Long-context quality

### Single-needle NIAH

| ctx | KV | GPUs | depths | result |
|---:|---|---:|---|---:|
| 16k | f16 | 1 | 0 / 25 / 50 / 75 / 100% | 5/5 |
| 64k | f16 | 1 | 5 depths | 5/5 |
| 128k | f16 | 1 | 5 depths | 5/5 |
| 256k | f16 | 1 | 5 depths | 5/5 |
| 256k | q8_0 | 1 | 5 depths | 5/5 |
| 256k | q4_0 | 1 | 5 depths | 5/5 |
| 1M | q8_0 | 2 | 0 / 50 / 100% | 3/3 |

### Three-needle NIAH (codes at 10/50/90%)

| ctx | KV | GPUs | result |
|---:|---|---:|---:|
| 64k | f16 | 1 | 3/3 codes found |
| 256k | f16 | 1 | 3/3 |
| 256k | q4_0 | 1 | 3/3 |
| 1M | q8_0 | 2 | 3/3 |

NIAH is saturated. It demonstrates that retrieval survives 1M and q4 KV, but it
does not measure multi-hop reasoning, aggregation, or summarization. RULER,
LongBench v2, and long summarization are still open.

---

## 5. Serving

4 slots, f16 KV, single GPU, prompt at 80% of the per-slot context, 128 output
tokens, prompt cache disabled, unique prompt per request.

| per-slot ctx | concurrency | TTFT | decode tok/s per request |
|---:|---:|---:|---:|
| 16k | 1 | 6.66 s | 72.9 |
| 16k | 2 | 13.1 s | 64.5 |
| 16k | 4 | 26.1 s | 45-50 |
| 32k | 1 | 13.2 s | 74.1 |
| 32k | 2 | 26.2 s | 60.6 |
| 32k | 4 | 52.5 s | 30-60 |

Prefill is the serving bottleneck: TTFT scales almost linearly with concurrency
on one GPU. Decode degrades modestly. For interactive serving, keep prompts
short and reserve long contexts for batch/agent jobs.

---

## 6. MTP

| ctx | KV | MTP | decode tok/s | acceptance |
|---:|---|---:|---:|---:|
| 16k | f16 | off | 70.3 | — |
| 16k | f16 | n=2 | **147.2** | 0.667 (36/54) |

MTP is a clear win for short decode. Test acceptance vs context before enabling
it for 256k+.

---

## 7. Recommended profiles

| use | profile |
|---|---|
| chat / 16k-64k | single GPU, f16 KV, MTP n=2 |
| 128k-256k | single GPU, f16 KV; q8_0 if VRAM headroom is needed |
| 256k-512k | single GPU, q8_0 or q4_0 KV |
| 1M single card | q4_0 KV, `-b 128 -ub 32`, expect ~45 min prefill |
| 1M two cards | q8_0 KV, layer split; f16 only when necessary |
| serving | `-np 4`, context per slot, MTP off for long prompts |

---

## 8. Open gaps

- RULER / LongBench v2 / long summarization / multi-turn retention.
- Full 300-item/32k confirm and full GSM8K (1319) / MBPP (500).
- KV-quality comparison beyond NIAH; NIAH is saturated and cannot separate
  f16/q8/q4 quality.
- Vision150 (release result 131/150) was not rerun in this campaign.
- Agentic tool loops beyond the Phase 0 smoke tool call.
- 1M f16 dual-GPU has <1 GB headroom; treat it as experimental.
- CUDA/macOS release assets remain build-from-tag.

---

## 9. Evidence and reproduce

- `results/2026-12/context-sweep.csv`, `context-sweep-dual.csv` — raw context
  cells.
- `results/2026-12/niah.csv` — single- and 3-needle probes.
- `results/2026-12/serving.csv` — concurrency probes.
- `results/2026-12/aime30-small-top12.jsonl`,
  `aime30-capped-32k.jsonl` — AIME screen and extension.
- `results/2026-12/lm-eval/*.json` — aggregated ARC, GSM8K, IFEval,
  HumanEval, and MBPP results.
- `results/2026-12/*.png` — decode and prefill plots.
- `scripts/bench-2026-12/` — the as-run drivers and the eval-only
  `perplexity-ple-noshare.patch`.
- `docs/evals.md` — the protocol reference.

---

## 10. Follow-up: 2026-12-21..23 selection and shrink campaign

The campaign above is the released small / previous-quality 2026-12 measurement. Later
work added PLE precision A/B, matched-size competitor gates (Unsloth/ISTA),
a matched-byte allocation sweep, the shrink sweep and 12 GB runtime profile,
and a Huawei MACaQ-R external comparator. Tables and paired statistics:
[`selection.md`](selection.md); server profiles: [`runtime.md`](runtime.md);
protocols: [`evals.md`](evals.md); summary:
[`../results/summary.md`](../results/summary.md). The released files remain
the small and previous-quality points above; D3 quality supersedes previous
quality (see [`strong-gate.md`](strong-gate.md)); shrink candidates are not
promoted.
