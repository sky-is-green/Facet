# First-pass proxy bake-off on quality-plus failure labels (2026-12-26)

Labels: 175 completed items from the 215-item quality failure set where the
quality-plus (gate/up IQ2_S->IQ3_XXS) rerun completed: IFEval 95 (44 strict
solved), Vision 8 (1), tools 41 (3), coding 15 (0), AIME+GPQA 16 (6). The 12
reasoning100 and remaining 28 AIME+GPQA failures were not run by the paused
quality-plus experiment.

The model-runtime probe excludes Vision (8 items; image prompts not supported by
the text-only probe), leaving **167 labelled items, 53 positives**:
IFEval 95 (44), tools 41 (3), AIME+GPQA 16 (6), coding 15 (0).

## Proxies tested
- **Behavioral/termination**: marker count/rate (49 single-token overthinking
  markers), token/char/line length, cap, rep8, unique-line/top-line repetition.
- **Output distribution** (quality model, final prompt token): next-token
  entropy, max prob, top1-top2 margin.
- **Router** (quality model prompt forward): router entropy, max prob, top-12
  mass, averaged over all prompt tokens and at the final prompt token.
- **Calibration-weighted routing** (activation-energy / Hessian-lite): per-layer
  per-expert calibration activation energy from imatrix `in_sum2`, weighted by
  top-12 router weights for each prompt token (mean and final token), for both
  the mixed-domain imatrix and the old WikiText imatrix; plus routing rarity from
  calibration counts.
- **Forward geometry (LLMGD-style)**: final prompt-token hidden state
  (`ffn_out-0..39` and `result_norm`) standardized against 126 disjoint synthetic
  calibration prompts; diagonal Mahalanobis, PCA-32 Mahalanobis + residual,
  cosine similarity, hidden norms.

Not computed in this pass: true Kronecker Hessian, closed-form gradient Fisher,
and TASA gradient trace -- the GGUF inference engine exposes forward/router/hidden
activations but no backward gradients/autograd; the compact PyTorch proxy was not
on the exact quantized weights. Activation-energy weighted routing is the
Hessian/Fisher-lite surrogate here.

## Results (n=167, 53 pos; base rate 31.7%)
Pooled AUC is strongly domain-confounded (domain flip rates: IFEval 46.3%,
AIME+GPQA 37.5%, tools 7.3%, coding 0%). `within-domain` is the AUC after
within-domain standardization of the feature (removes domain mean/scale).

| proxy | pooled AUC (AP) | within-domain AUC [bootstrap 95% CI] | IFEval / tools / AIME AUC |
|---|---:|---:|---:|
| **energy_mixed_mean** | **0.753** (0.574) | **0.612** [0.523, 0.700] | 0.685 / 0.149 / 0.717 |
| energy_wiki_mean | 0.726 (0.534) | 0.519 [0.427, 0.614] | 0.594 / 0.088 / 0.650 |
| geom_cos_final (lower=flip) | 0.728* (0.225) | 0.441 [0.348, 0.538] | 0.340 / 0.588 / 0.817 |
| router_top12_mass_mean | 0.713 (0.501) | 0.513 [0.409, 0.612] | 0.532 / 0.333 / 0.367 |
| router_top12_mass_last (lower=flip) | 0.710* (0.225) | 0.455 [0.364, 0.552] | 0.508 / 0.386 / 0.283 |
| llmgd_diag_maha_mean | 0.703 (0.566) | 0.542 [0.449, 0.636] | 0.611 / 0.439 / 0.350 |
| router_max_prob_mean | 0.702 (0.480) | 0.509 [0.407, 0.611] | 0.522 / 0.544 / 0.267 |
| router_entropy_last | 0.699 (0.484) | 0.513 [0.416, 0.609] | 0.493 / 0.237 / 0.717 |
| llmgd_pca_resid_final | 0.670 (0.584) | 0.561 | 0.661 / 0.412 / 0.267 |
| completion_tokens (lower=flip) | 0.680* (0.292) | 0.534 [0.453, 0.607] | 0.500 / 0.693 / 0.483 |
| marker_rate_per_1k (lower=flip) | 0.558* (0.339) | 0.547 | 0.388 / 0.618 / 0.383 |
| next_entropy | 0.542 (0.416) | 0.528 | 0.528 / 0.500 / 0.500 |
| next_margin | 0.503 (0.357) | 0.503 | 0.513 / 0.640 / 0.417 |

`*` pooled best-direction AUC when raw AUC is below 0.5. Full table:
`calibration/proxy/bakeoff_domain_adjusted.json` (also `bakeoff_results.json`).

## Read
1. **Only the mixed-calibration activation-energy proxy has a modest
   domain-controlled signal** (`within-domain AUC 0.612`, CI excludes 0.5;
   energy_wiki_mean only 0.519). It is positive on IFEval and AIME+GPQA; the
   tools estimate is reversed on only 3 positive items, so treat that as noisy.
   Mixed-calibration activation energy beats old WikiText activation energy on
   this label set, consistent with the calibration-domain lever.
2. **Router frequency/entropy and hidden-state geometry have high pooled AUC
   (~0.70-0.73) that mostly collapses after domain standardization (~0.51-0.56)**
   -- they largely separate task domains, not flips within a domain.
3. **Termination/overthinking markers, next-token entropy/margin, and cap/length
   features do not predict quality-plus flips** (within-domain ~0.50-0.56).
   The earlier marker bias shortened outputs and helped a few pilot items, but
   marker rate is not a general proxy for which failures higher precision fixes.
4. **Implication:** don't build the allocator around a generic scalar Hessian,
   router, or overthinking-marker proxy. The best candidate to iterate is the
   calibration activation-energy / capability-routing sensitivity (with mixed
   calibration), but the within-domain signal is only moderate; expand labels
   (finish the remaining quality-plus failure items) and test group-level
   activation-energy sensitivities before/alongside a true backward Fisher/Hessian
   proxy.
