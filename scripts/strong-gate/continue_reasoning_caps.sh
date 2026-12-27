#!/usr/bin/env bash
set -uo pipefail
source /home/penis/Desktop/work/facet-finish/strong-gate/rerun_caps_common.sh
PORT=1353
# 2 slots x 96K context; continuation adds 32K to the existing 64K prefix
start_server "$LOGS/server-quality-cont-reasoning.log" $PORT \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 196608 -np 2 -ngl 99 -fa on -fit off -cmoe --jinja || exit 1
echo "CONT_REASONING start $(date -u +%FT%TZ)"
"$PY" "$SG/rerun_continue.py" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --family reasoning --items "$SG/items/rerun/reasoning100-caps.jsonl" \
  --raw "$SG/results/quality/reasoning100-64k-xhigh.jsonl" \
  --out "$SG/results/quality-caps/cont-reasoning100-96k-xhigh.jsonl" \
  --extra-tokens 32768 --concurrency 2 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --effort xhigh --thinking on > "$LOGS/quality-cont-reasoning.eval.log" 2>&1
rc=$?; stop_server
echo "CONT_REASONING done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/quality-cont-reasoning.eval.log")"
exit $rc
