# D3 quality strong gate (2026-12-29)

Current quality = D3 (`Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_S-IQ3_XXS.gguf`).
D3 was evaluated through Strata `q4_facet` on GPU1; the small reference is the
frozen Loom cap-extended strong gate (archived under `docs/strong-gate-previous-quality.md`).

- `raw/`: PPL/IFEval/tools/vision/reasoning JSONL and lm-eval samples
- `caps/`: IFEval strict-failure cap reruns (4096) and coding language-aware audit
- `ppl/`: Strata teacher-forced PPL summaries/logs (four corpora)
- `choice/`: HellaSwag/WinoGrande task records and summaries
- `summary-D3-strata.json` / `.txt`: consolidated summary and paired stats
- `config-D3-*.json`: Strata scoring/serving configs used
- scripts: `scripts/strong-gate-d3/`, build scripts `scripts/d3-quality/`

Protocol, harness corrections, caveats and results: `docs/strong-gate.md`.
