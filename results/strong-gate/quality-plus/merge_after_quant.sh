#!/usr/bin/env bash
set -euo pipefail
cd /home/penis/Desktop/work/facet-finish/strong-gate
# wait for quant process to finish if still running
while pgrep -f '[q]uantize_plus.sh' >/dev/null 2>&1; do sleep 10; done
/home/penis/Desktop/work/.envs/scion-rocm/bin/python quality-plus/merge_plus.py > quality-plus/merge.log 2>&1
echo MERGE_DONE $(date -u +%FT%TZ)
tail -n 5 quality-plus/merge.log
