# Facet release gates

Status: private. Not ready. This file is the gate list for the public flip.

## Hard gates

| # | gate | current state | work | where |
|---|---|---|---|---|
| G1 | Engine build | local HIP build passes with `LLAMA_BUILD_UI=OFF` + `LLAMA_USE_PREBUILT_UI=OFF`; CUDA still untested | build CUDA with `GGML_CUDA_NCCL=OFF`; small-point 16k + MTP + 20x512 PPL smoke | local source + NVIDIA pod |
| G2 | Vision | **done:** vision150 **131/150** (DocVQA 50/50, ChartQA 48/50, MMMU 33/50; 15 MMMU items hit the 1024 cap); full 27-block F16 mmproj (0.90 GB) uploaded to the private HF repo | — | local |
| G3 | Confirm | 30-item AIME screen only; the 300-item set and harness are in `eval/`; the tools loop is smoke-tested (calendar, 3 calls, correct) | the 300-item/32k `qwen4-hard-v1` (reasoning/coding/tools) | local or pod |
| G4 | Docs/usability | **done:** names/runtime/vision/README/releases/docs/evals/card/SHA synced; card, SHA, eval, and mmproj uploaded to the private HF repo (commit `ba07747`) | final quickstart check | local |
| G5 | Public state | HF and GitHub private; the card links to private repos | engine/exporter public; the user’s explicit flip approval | user |

Current: G2 and G4 are closed in the private staging repos. G1 (CUDA) and G3
(300-item confirm) are the remaining hard gates; G5 needs the user's explicit
approval after those.

## Critical path

1. **G1**: the engine is the product. Fix the CUDA build, then prove the small point on NVIDIA.
2. **G2**: the vision tower is part of the base model; the release is not complete without it.
3. **G3**: the 30-item screen is directional; the public claim needs the 300.
4. **G4**: the docs and quickstart must match the shipped files and the working build.
5. **G5**: only after 1-4, with an explicit “yes, flip it” from the user.

## Explicit non-goals for this release

- The Scion ternary phase 1 (Q2_0_G128/LSQ/imatrix/corrections) is separate work.
- The Hadamard absorption and full-model correction training stay in the ternary branch.
- No pod spend, no visibility change, and no publication without a named approval.

## Notes

- The local box is AMD/HIP; the CUDA build must be tested on an NVIDIA target.
- The Facet package’s body/expert types are standard; the `Q4_0_G128` PLE table
  type and the top-k/MTP controls are fork features.
- The baked top-12 and the separate table are by design, not caveats.
