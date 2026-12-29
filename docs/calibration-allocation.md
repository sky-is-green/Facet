# Calibration, capability profiling, and allocation experiments

> **Historical (2026-12-29 update):** this experiment used the **previous
> quality** body (superseded by D3 on 2026-12-29; see
> [`strong-gate.md`](strong-gate.md)). The numbers below are archived against
> that previous-quality baseline.

Date: 2026-12-26. This line asked whether calibration data and principled
importance allocation can improve Facet's fixed tensor maps. It produced a
tested mixed-domain imatrix body, a failure-set proxy bake-off, and a small
group-energy stability test. No release file or recipe was changed; the
candidate bodies/imatrix binaries stay in the working archive. Findings,
summaries, scripts and small data are staged under
[`results/calibration-allocation/`](../results/calibration-allocation/);
literature notes are in
[`research/quant-allocation-research.md`](research/quant-allocation-research.md).

## 1. Mixed-domain calibration imatrix

Goal: test whether calibration data curated across capabilities improves the
released quality recipe without changing tensor types or bitmaps.

- **Eval-disjoint corpus** (`corpus-manifest.json`, 159,858 tokens):
  - self-generated model traces on 126 synthetic non-eval prompts (math,
    instruction, code, general, logic): 95,978 tokens;
  - WikiText-2 **train** (not test): 38,377 tokens;
  - local Python stdlib code text: 25,503 tokens.
- **Imatrix** (`imatrix-mixed.gguf`, 3048 entries) was computed with
  `llama-imatrix` on the released quality body + lazy PLE table (the 66 GB F16
  body does not fit the local 20 GB card). Peak VRAM 13.5 GB; 256 chunks.
  Note: statistics therefore come from the released quantized weights, not the
  FP16 checkpoint.
- **Body** `quality-calibmix.gguf` was built with the exact quality recipe and
  merged with release tensors for compatibility:
  - same size 15,000,906,080 bytes, same 1053 tensor names/order/types/shapes;
  - 743 tensors byte-identical; 310 changed (120 routed experts: 80 IQ2_S
    gate/up + 40 IQ3_XXS down; 190 Q6_K attention/SSM/misc);
  - 274 release tensors kept for compatibility (242 hc Q6_K where the local
    quantizer emitted Q8_0, 32 MTP) plus 6 PLE small tensors from release;
  - SHA-256 in [`model-manifest.json`](../results/calibration-allocation/model-manifest.json).

### Phase A results (quality-calibmix vs released quality)

- **PPL** slightly lower on all four domains, all within standard error:
  WikiText-2 7.4644 vs 7.4728; C4-val 12.7231 vs 12.7687; GSM8K-train 1.6129
  vs 1.6153; code-eval 1.6214 vs 1.6229.
- **AIME-30**: raw 21/30 both; quality-calibmix had 8 raw caps vs 6. After
  +32K exact-prefix continuation: **26/30 effective** (3 still capped, 1 wrong)
  vs **23/30** released quality (4 capped, 3 wrong). Paired effective: 3 wins,
  0 losses, exact p=0.25 — directional, not significant.
- **IFEval-541**: raw 1024 strict 432 / loose 446 (43 caps) vs baseline
  435/454 (18 caps); after fresh 4096 reruns for all caps: **448 strict /
  463 loose** vs released quality **446 / 465** — tied (strict p=0.90,
  loose p=0.90).

Details and paired item records:
[`phaseA-comparison.json`](../results/calibration-allocation/results/phaseA-comparison.json).

### Combined with global overthinking bias

The candidate was also combined with the λ=2.0 marker bias on 44 prior
quality-plus failure items (AIME 7 + GPQA 37, 32K):

| set | quality control | λ=2.0 only | calibmix + λ=2.0 |
|---|---:|---:|---:|
| AIME 7 | 1/7 | 2/7 | 2/7 |
| GPQA 37 | 6/37 | 9/37 | 8/37 |
| pooled 44 | 7 | 11 | 10 |

Combined vs λ=2 only: 4 wins / 5 losses (p=1.0). The two modifications did not
stack. See [`combined-fail-bias-summary.json`](../results/calibration-allocation/results/combined-fail-bias-summary.json).

## 2. Proxy bake-off on the quality-plus failure labels

Question: does any cheap sensitivity proxy predict which of the 175 completed
quality-plus failure items flip? The runtime probe evaluated 167 text items
(Vision 8 excluded because the probe is text-only); 53 positives.

Proxies tested:
- behavioral/termination: overthinking-marker count/rate, cap, length, rep8,
  unique/top-line repetition;
- output distribution: next-token entropy, max prob, top-1/2 margin at the final
  prompt token;
- MoE router: entropy, max prob, top-12 mass over prompt tokens / final token;
- calibration activation-energy weighted routing ("Hessian/Fisher-lite"):
  imatrix `in_sum2` activation energy per expert weighted by top-12 router
  weights, using mixed-domain vs old WikiText imatrix, plus routing rarity;
- LLMGD-style forward geometry: final-prompt-token layer hidden states vs 126
  disjoint calibration prompts (diagonal Mahalanobis, PCA-32 Mahalanobis and
  residual, cosine, norms).

True Kronecker Hessian, backward gradient Fisher and TASA gradient trace were
not runnable from GGUF inference in this pass; activation-energy weighting is
the forward-only substitute.

Key results (n=167, 53 positives; pooled AUCs are domain-confounded; base flip
rates: IFEval 46.3%, AIME+GPQA 37.5%, tools 7.3%, coding 0%):

| proxy | pooled AUC (AP) | within-domain-standardized AUC [95% CI] |
|---|---:|---:|
| **energy_mixed_mean** | **0.753** (0.574) | **0.612 [0.523, 0.700]** |
| energy_wiki_mean | 0.726 (0.534) | 0.519 [0.427, 0.614] |
| geom_cos_final (lower=flip) | 0.728* (0.225) | 0.441 [0.348, 0.538] |
| router_top12_mass_mean | 0.713 (0.501) | 0.513 [0.409, 0.612] |
| LLMGD diag Mahalanobis | 0.703 (0.566) | 0.542 [0.449, 0.636] |
| marker_rate_per_1k | 0.558* | 0.547 |
| next_entropy | 0.542 | 0.528 |

`*` best-direction pooled AUC if raw AUC < 0.5.

Only the mixed-calibration activation-energy proxy showed a modest
domain-controlled signal (within-domain AUC 0.612, CI excludes 0.5); it beat
WikiText energy and was positive on IFEval (0.685) and AIME+GPQA (0.717),
reversed on tools (0.149, only 3 positives). Router/geometry pooled AUCs mostly
collapsed within domains. Termination markers and next-token entropy were near
chance. Full table:
[`PROXY-BAKEOFF.md`](../results/calibration-allocation/proxy/PROXY-BAKEOFF.md),
[`bakeoff_domain_adjusted.json`](../results/calibration-allocation/proxy/bakeoff_domain_adjusted.json).

## 3. Group-level activation-energy short test (closed negative)

We converted the activation-energy signal to the 120 routed-expert tensors
(40 layers × gate/up/down) using four imatrices: WikiText, mixed, reasoning-only
self-traces, and code+instruction.

- **Ranking is essentially domain-invariant and unchanged by mixed
  calibration**: pairwise group-rank Spearman **0.996–0.999**; mixed vs WikiText
  top-12 overlap **12/12**, top-24 24/24, top-40 39/40; max rank shift 16.
- **Gate and up are indistinguishable** (identical per-expert activation energy
  and routing counts, max diff 0 across all layers).
- **Total energy mostly reproduces routing count** (per-expert Spearman median
  0.996; normalized per-event energy vs count 0.05).
- **Per-expert ranking is unstable across domains**: reasoning vs codeinst
  top-200 overlap only **15/200** (Spearman 0.740); WikiText vs mixed 73/200.
- **Role-level energy is anti-aligned with the released quality bit allocation**:
  quality assigns 2.5625 bpw to gate/up and 3.0625 bpw to down (small:
  2.3125/2.5625), while mixed energy is ~9× higher on gate/up than down
  (Spearman with assigned bpw −0.762 total, −0.478 RMS).

Verdict: activation-energy routing alone is not a usable allocator proxy; it
reduces to layer-depth/routing frequency, cannot separate gate vs up, disagrees
with the effective released recipe, and is unstable at expert granularity. The
allocator/RCO search was therefore not built. Details:
[`GROUP-ENERGY-SHORT-TEST.md`](../results/calibration-allocation/proxy/GROUP-ENERGY-SHORT-TEST.md).

## Status / next steps

- Keep the current release recipe; no promotion from this line.
- If revisited, a genuine backward Fisher/Hessian or weight-error ×
  activation-curvature proxy (validated on held-out failure labels and a
  micro-gate) is needed before an exact-budget allocator is worth building.
- Remaining measurement gap: teacher-relative KL/top-1 vs BF16/FP8 is still
  blocked on the local 20 GB GPU / 30 GB RAM and needs a larger GPU/pod or
  streaming approval.
