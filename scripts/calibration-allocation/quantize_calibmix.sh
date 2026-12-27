#!/usr/bin/env bash
set -euo pipefail
cd /home/penis/Desktop/work/facet-finish
BIN=/home/penis/Desktop/work/loom-scion-absorb/build-hip-release/bin/llama-quantize
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
echo "CALIB_QUANT start $(date -u +%FT%TZ)"
"$BIN" --imatrix calibration/imatrix-mixed.gguf \
  --tensor-type-file sweep/recipes/baseline-quality.txt \
  --tensor-type ffn_gate_inp=f16 \
  --token-embedding-type q5_k --output-tensor-type q5_k \
  sweep/inputs/f16-body.gguf calibration/newqual-core.gguf q6_k \
  > calibration/logs/quant-calibmix.log 2>&1
echo "CALIB_QUANT_CORE done $(date -u +%FT%TZ) $(stat -c%s calibration/newqual-core.gguf)"
"$PY" calibration/merge_calib_body.py > calibration/logs/merge-calibmix.log 2>&1
echo "CALIB_MERGE done $(date -u +%FT%TZ) $(tail -n1 calibration/logs/merge-calibmix.log)"
