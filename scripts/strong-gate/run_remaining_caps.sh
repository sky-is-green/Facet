#!/usr/bin/env bash
# Wait for the in-flight AIME/MATH continuation run, then run remaining cap diagnostics sequentially.
set -uo pipefail
SG=/home/penis/Desktop/work/facet-finish/strong-gate
LOGS=$SG/logs/rerun
# Wait for the current phase to finish (script and its server stop together).
while pgrep -f '[c]ontinue_reason_small.sh' >/dev/null 2>&1; do sleep 20; done
sleep 5
for script in continue_gpqa_caps.sh continue_reasoning_caps.sh continue_coding_caps.sh rerun_ifeval_caps.sh; do
  echo "CHAIN_START $script $(date -u +%FT%TZ)"
  "$SG/$script" > "$LOGS/chain-${script%.sh}.out" 2>&1
  rc=$?
  echo "CHAIN_DONE $script rc=$rc $(date -u +%FT%TZ)"
done
# Also continue the 2 vision caps that still hit 4096? handled separately / optional.
echo "CHAIN_ALL_DONE $(date -u +%FT%TZ)"
