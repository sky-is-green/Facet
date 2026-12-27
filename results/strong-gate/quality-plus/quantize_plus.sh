#!/usr/bin/env bash
set -euo pipefail
cd /home/penis/Desktop/work/facet-finish
BIN=/home/penis/Desktop/work/loom-scion-absorb/build-hip-release/bin/llama-quantize
SG=/home/penis/Desktop/work/facet-finish/strong-gate
mkdir -p "$SG/quality-plus"
echo "PLUS_QUANT_START $(date -u +%FT%TZ)"
"$BIN" --imatrix sweep/inputs/imatrix.gguf \
  --tensor-type-file "$SG/quality-plus/recipe-gateup-iq3xxs.txt" \
  --tensor-type ffn_gate_inp=f16 \
  --token-embedding-type q5_k --output-tensor-type q5_k \
  sweep/inputs/f16-body.gguf "$SG/quality-plus/plus-core.gguf" q6_k \
  > "$SG/quality-plus/quant.log" 2>&1
echo "PLUS_QUANT_DONE size=$(stat -c%s "$SG/quality-plus/plus-core.gguf") $(date -u +%FT%TZ)"
tail -n 6 "$SG/quality-plus/quant.log"
