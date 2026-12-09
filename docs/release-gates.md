# Facet release gates

Status: private. Not ready. This file is the gate list for the public flip.

## Hard gates

| # | gate | current state | work | where |
|---|---|---|---|---|
| G1 | Engine build | local HIP build passes with `LLAMA_BUILD_UI=OFF` + `LLAMA_USE_PREBUILT_UI=OFF`; CUDA still untested | build CUDA on a 4090/3090-class 24 GB card with `GGML_CUDA_NCCL=OFF`; small-point 16k + MTP + 20x512 PPL smoke | 24 GB NVIDIA pod |
| G2 | Vision | **done:** vision150 **131/150** (DocVQA 50/50, ChartQA 48/50, MMMU 33/50; 15 MMMU items hit the 1024 cap); full 27-block F16 mmproj (0.90 GB) uploaded to the private HF repo | — | local |
| G3 | Confirm | 30-item AIME screen only; the 300-item set and harness are in `eval/`; the tools loop is smoke-tested; a full 32k reasoning item passes locally (10,590 tokens, 192s, correct) | the 300-item/32k `qwen4-hard-v1` (reasoning/coding/tools); local small point is ~10-16h, a 4090 pod is faster | local or 24 GB NVIDIA pod |
| G4 | Docs/usability | **done:** names/runtime/vision/README/releases/docs/evals/card/SHA synced; card, SHA, eval, and mmproj uploaded to the private HF repo (commit `ba07747`) | final quickstart check | local |
| G5 | Public state | HF and GitHub private; the card links to private repos | engine/exporter public; the user’s explicit flip approval | user |

Current: G2 and G4 are closed in the private staging repos. G1 (CUDA) and G3
(300-item confirm) are the remaining hard gates; G5 needs the user's explicit
approval after those.

## Critical path

1. **G1**: the engine is the product. Build CUDA on a 24 GB card, then prove the small point on NVIDIA.
2. **G2**: done; the vision tower is shipped as the F16 mmproj.
3. **G3**: the 30-item screen is directional; the public claim needs the 300. It can run locally or on the same 24 GB pod.
4. **G4**: done in private staging; final quickstart check.
5. **G5**: only after 1-4, with an explicit “yes, flip it” from the user.

## Explicit non-goals for this release

- The Scion ternary phase 1 (Q2_0_G128/LSQ/imatrix/corrections) is separate work.
- The Hadamard absorption and full-model correction training stay in the ternary branch.
- No pod spend, no visibility change, and no publication without a named approval.

## Notes

- The local box is AMD/HIP; the CUDA build must be tested on an NVIDIA target.
- G1/G3 do **not** need an A100. A 4090/3090-class 24 GB card is enough for the
  CUDA build and the release smoke. The A100 80 GB is for the ternary/full-model
  correction work.
- The 32k local smoke (small point) passed: one reasoning item, 10,590 tokens,
  192 s, correct. The full 300 at that rate is long but feasible locally.
- The Facet package’s body/expert types are standard; the `Q4_0_G128` PLE table
  type and the top-k/MTP controls are fork features.
- The baked top-12 and the separate table are by design, not caveats.
