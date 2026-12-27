#!/usr/bin/env bash
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
while pgrep -f '[r]un_generate_traces.sh' >/dev/null 2>&1; do sleep 15; done
sleep 5
./calibration/run_generate_traces2.sh > calibration/logs/generate2.out 2>&1
echo GEN2_CHAIN_DONE $(date -u +%FT%TZ)
