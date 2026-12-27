#!/usr/bin/env bash
set -uo pipefail
SG=/home/penis/Desktop/work/facet-finish/strong-gate
LOGS=$SG/logs/quality-plus
mkdir -p "$LOGS"
while pgrep -f '[m]erge_after_quant.sh' >/dev/null 2>&1; do sleep 15; done
sleep 5
MODEL=$SG/quality-plus/quality-plus-IQ3_XXS-gateup-down.gguf
if [ ! -s "$MODEL" ]; then echo "PLUS_MODEL_MISSING $MODEL $(date -u +%FT%TZ)"; exit 1; fi
echo "PLUS_FAIL_CHAIN_START $(date -u +%FT%TZ) model_size=$(stat -c%s "$MODEL")"
"$SG/run_quality_plus_fail.sh" > "$LOGS/plus-fail-run.out" 2>&1
echo "PLUS_FAIL_CHAIN_DONE rc=$? $(date -u +%FT%TZ)"
