#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/penis/Desktop/work/facet-capability
W=$ROOT/strata-small-d1
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
cd "$ROOT"
echo "RUN_ALL_START $(date -Is)" > "$W/run-status.log"
"$W/run_ppl.sh" > "$W/logs/ppl-run.log" 2>&1
rc=$?
echo "STAGE ppl rc=$rc $(date -Is)" >> "$W/run-status.log"
if [ $rc -ne 0 ]; then echo "ABORT ppl rc=$rc $(date -Is)" >> "$W/run-status.log"; exit $rc; fi
"$PY" "$W/strata_choice_eval.py" --task both --config "$W/config-small-d1-choice.json" --out "$W/results/choice" > "$W/logs/choice.log" 2>&1
rc=$?
echo "STAGE choice rc=$rc $(date -Is)" >> "$W/run-status.log"
if [ $rc -ne 0 ]; then echo "ABORT choice rc=$rc $(date -Is)" >> "$W/run-status.log"; exit $rc; fi
"$PY" "$W/run_strata_battery.py" > "$W/logs/battery.log" 2>&1
rc=$?
echo "STAGE battery rc=$rc $(date -Is)" >> "$W/run-status.log"
echo "RUN_ALL_DONE $(date -Is)" >> "$W/run-status.log"
exit $rc
