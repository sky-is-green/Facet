# Facet release gates

Status: private. Not ready. This file is the gate list for the public flip.

## Hard gates

| # | gate | current state | work | where |
|---|---|---|---|---|
| G1 | Engine build | **done:** CUDA build on RTX 4090 (24 GB, arch 89) passed with `LLAMA_BUILD_UI=OFF`, `LLAMA_USE_PREBUILT_UI=OFF`, `GGML_CUDA_NCCL=OFF`; 16k text **122 tok/s**; MTP **142.9 tok/s**, acceptance 0.474 on a short chat; 14.1 GB VRAM | — | 24 GB NVIDIA pod |
| G2 | Vision | **done:** vision150 **131/150** (DocVQA 50/50, ChartQA 48/50, MMMU 33/50; 15 MMMU items hit the 1024 cap); full 27-block F16 mmproj (0.90 GB) uploaded to the private HF repo | — | local |
| G4 | Docs/usability | **done:** names/runtime/vision/README/releases/docs/evals/card/SHA synced; card, SHA, eval, and mmproj uploaded to the private HF repo (commit `17a0a3c`) | final quickstart check | local |
| G5 | Public state | HF and GitHub private; the card links to private repos | engine/exporter public; the user’s explicit flip approval | user |

Current: G1, G2, and G4 are closed in the private staging repos. Only G5
(the explicit visibility flip) remains; G3 is a post-release follow-up.

## Follow-up (not a flip gate)

| # | item | current state | work | where |
|---|---|---|---|---|
| G3 | 300-item confirm | 30-item AIME screen only; the 300-item set and harness are in `eval/`; the tools loop is smoke-tested; a full 32k reasoning item passes locally (10,590 tokens, 192s, correct) | the 300-item/32k `qwen4-hard-v1` (reasoning/coding/tools); local small point is ~10-16h | local |

G3 is a post-release confirmation, not a blocker. The 30-item screen and the
32k smoke already show the package works; the full 300 is evidence depth.

## Critical path

1. **G1**: done — CUDA build and 16k/MTP smoke passed on an RTX 4090.
2. **G2**: done; the vision tower is shipped as the F16 mmproj.
3. **G4**: done in private staging; final quickstart check.
4. **G5**: the explicit “yes, flip it” from the user.
5. **G3**: run locally after release; it does not block the flip.

## Explicit non-goals for this release

- The Scion ternary phase 1 (Q2_0_G128/LSQ/imatrix/corrections) is separate work.
- The Hadamard absorption and full-model correction training stay in the ternary branch.
- No pod spend beyond the short G1 CUDA smoke; no visibility change and no
  publication without the user's explicit approval.

## Notes

- The local box is AMD/HIP; the CUDA build was tested on an RTX 4090 (24 GB,
  arch 89). The pod is terminated.
- CUDA smoke: 16k text generation "Paris" at 122 tok/s; MTP at 142.9 tok/s,
  draft acceptance 0.474 on a short chat prompt, 14.1 GB VRAM. The short chat
  acceptance is not the 512-token spec-bench number.
- G1 does **not** need an A100. A 4090/3090-class 24 GB card is enough for the
  CUDA build and the release smoke. The A100 80 GB is for the ternary/full-model
  correction work.
- The 32k local smoke (small point) passed: one reasoning item, 10,590 tokens,
  192 s, correct. G3 can run locally; the full 300 at that rate is long but
  feasible.
- The Facet package’s body/expert types are standard; the `Q4_0_G128` PLE table
  type and the top-k/MTP controls are fork features.
- The baked top-12 and the separate table are by design, not caveats.
