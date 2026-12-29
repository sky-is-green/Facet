# Quality-plus precision-headroom ablation (partial; weights scrapped)

> **Historical (2026-12-29 update):** this experiment used the **previous
> quality** body (superseded by D3 on 2026-12-29; see
> [`strong-gate.md`](strong-gate.md)). The numbers below are archived against
> that previous-quality baseline.

Date: 2026-12-25/26. This was a diagnostic ablation on the released quality
body, not a candidate release. Its GGUF weights have been **scrapped**; the
scripts, recipe, verification, raw completed outputs and findings are retained
under [`results/strong-gate/quality-plus/`](../results/strong-gate/quality-plus/)
and [`results/strong-gate/quality-plus-fail/`](../results/strong-gate/quality-plus-fail/).

## What was built

Starting from the released quality body, the 80 routed-expert gate/up tensors
were re-quantized `IQ2_S → IQ3_XXS`; the routed down tensors and all other
tensors were left byte-identical (the down tensors were already `IQ3_XXS`).

- Tensor verification: 1053 tensors in both bodies, **80 changed gate/up**,
  **973 identical**, zero issues.
- Body size: 16.343 GB vs 15.001 GB released quality.
- Scrapped artifact provenance (sizes + SHA-256 of the deleted GGUF files):
  [`scrubbed-artifact.json`](../results/strong-gate/quality-plus-fail/scrubbed-artifact.json).
- Build/merge scripts and recipe remain in
  [`results/strong-gate/quality-plus/`](../results/strong-gate/quality-plus/).

## Failure-only evaluation (stopped early; incomplete)

The test reran items that the released quality point had failed. It was **not**
run on previously passing items, so these are conditional rescue rates, not
full benchmark scores.

| task on quality failures | coverage | result at extended budget |
|---|---:|---|
| IFEval strict failures | 95/95 (+4096) | **44 strict solved**, 12 loose-only, 39 fail |
| Vision150 failures | 8/8 (+4096) | **1 solved**, 7 fail |
| Tools100 strict failures | 41/41 | **3 solved**, 38 fail |
| Coding25 diagnostic failures | 15/15 (32K) | **0 solved**, 5 wrong, 10 capped |
| AIME+GPQA failures | **16/44** (64K) | **6 solved** (4 AIME, 2 GPQA), 6 capped, 4 wrong |
| reasoning100 failures | 0/12 | not run |

Completed labels: 175/215. Remaining unrun: 28 AIME+GPQA and 12 reasoning100.
The raw per-item outcome table is
[`quality-plus-fail-summary.json`](../results/strong-gate/quality-plus-fail/quality-plus-fail-summary.json).
The 175 completed failure labels were later used as the held-out evaluation
set for the proxy bake-off (see [`calibration-allocation.md`](calibration-allocation.md)).

## Findings and caveats

- Upgrading only 80 gate/up tensors rescued a large fraction of IFEval strict
  failures (44/95) and several hard reasoning failures (6/16 evaluated), showing
  that the released quality point still has precision headroom in gate/up bits.
- It is **partial and failure-only**: no claim is made about previously passing
  items, full benchmark scores, or whether the larger body is worth its cost.
- The body was 16.343 GB, not a size improvement; the line was archived as a
  precision-headroom diagnostic, not promoted or uploaded as a model.
