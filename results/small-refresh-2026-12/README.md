# Small-refresh candidate evidence (2026-12-29..31)

These two candidates were evaluated through the same Strata `q4_facet`
strong-gate battery as D3, against the frozen Loom small reference and D3.
Neither was promoted; the released small checkpoint is unchanged.

| candidate | body | package (+ table + F16 mmproj) | verdict |
|---|---:|---:|---|
| `small-tail20-gateupS-MTPQ4K` | 12,845,607,264 B | 24,305,127,776 B | mixed; 8.2 MB smaller, no significant win |
| `small-D1-MTPQ4K` | 12,848,687,456 B | 24,308,207,968 B | mixed; significant Vision150 regression vs small |

- `tail20/`: `REPORT.md`, `summary.json`, raw JSONL/lm-eval samples, IFEval/coding
  cap reruns, PPL summaries, HS/WG task records, and run configs.
- `d1/`: same layout plus the single-item Vision cap rerun (`caps/vision-*`).
- Runners copied for provenance under `scripts/small-refresh-2026-12/`.
- Full session report (D3 and both small candidates):
  [`docs/research/2026-12-session-report.md`](../../docs/research/2026-12-session-report.md).
- Current release gate: [`docs/strong-gate.md`](../../docs/strong-gate.md).

The raw candidate bodies and Strata prep directories remain in the local
working archive (`work/facet-capability/`); no candidate weights were uploaded
or committed.
