# Short test: group-level activation-energy sensitivity proxy (2026-12-26)

Goal: do mixed-domain / domain-split activation energy rankings for the 120
routed-expert tensors differentiate groups enough to justify an allocator?

## Data
Imatrices computed on quality body + lazy PLE table (no -cmoe):
- `sweep/inputs/imatrix.gguf` (WikiText-2 train, old)
- `calibration/imatrix-mixed.gguf` (mixed self traces + WikiText train + code)
- `calibration/proxy/imatrix-reasoning.gguf` (math/logic/general self traces, 175 chunks)
- `calibration/proxy/imatrix-codeinst.gguf` (code/instruction self traces + code text, 190 chunks)
Both domain matrices completed rc=0; ~377 MB each; GPU1 idle afterward.

## Group-level stability (120 routed-expert tensors: 40 layers x gate/up/down)
Metrics: total activation energy (`energy_total`), energy per routing event
(`energy_per_event`), and RMS activation (`rms_activation`).

| comparison | rho (total) | top12 overlap | top24 overlap | top40 overlap |
|---|---:|---:|---:|---:|
| wiki vs mixed | 0.998 | 12/12 | 24/24 | 39/40 |
| wiki vs reasoning | 0.996 | 10/12 | 24/24 | 38/40 |
| wiki vs codeinst | 0.996 | 12/12 | 24/24 | 38/40 |
| mixed vs reasoning | 0.998 | 10/12 | 24/24 | 39/40 |
| mixed vs codeinst | 0.999 | 12/12 | 24/24 | 39/40 |
| reasoning vs codeinst | 0.996 | 10/12 | 24/24 | 39/40 |

`rms_activation` correlations are 0.993-0.999; top12 10-12/12. No domain
materially reorders the 120 groups; mixed vs WikiText is essentially identical.
Top groups are dominated by last layers (L33-L39 especially gate/up, plus L39/L26 down).

## Other checks
- **Gate vs up identical:** per-expert activation energy max diff = 0 across all
  40 layers (they share input activations); routing counts identical across
  gate/up/down within each layer.
- **Total energy mostly routing frequency:** per-expert total energy vs expert
  count Spearman mean 0.956, median 0.996; per-event energy vs count mean 0.051.
- **Expert granularity unstable across domains:** wiki vs mixed expert-energy
  rho = 0.685, top-200 overlap 73/200; reasoning vs codeinst rho = 0.740,
  top-200 overlap only **15/200**.
- **Role-level anti-aligned with released bits:** quality uses 2.5625 bpw for
  gate/up and 3.0625 bpw for down (small: 2.3125 / 2.5625), while mixed energy
  is ~9x larger for gate/up than down; Spearman(energy_total, assigned bpw) =
  **-0.762** (rms: -0.478). Total activation energy alone would move bits away
  from the released quality recipe.

## Verdict
Do not build the allocator on activation-energy / calibration-energy routing.
At tensor-group level it is essentially domain-invariant and indistinguishable
from a layer-depth/routing-frequency prior, cannot separate gate from up,
anti-aligns with the released quality bit assignment, and becomes unstable at
per-expert granularity across domains. The earlier per-item mixed-energy AUC
(.612) was a moderate item-level correlate, not evidence of a usable tensor
sensitivity ranking. Archive this proxy line and pivot to finishing the package
/ eval gaps (or only revisit with a true weight-error x activation-curvature
proxy validated by a micro-gate).

Artifacts: `group_energy_report.json`, `group_energy_extra.json`,
`group_energy_matrix.tsv`.
