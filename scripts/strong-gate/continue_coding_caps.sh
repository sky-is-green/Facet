#!/usr/bin/env bash
set -uo pipefail
source /home/penis/Desktop/work/facet-finish/strong-gate/rerun_caps_common.sh
PORT=1354
# 2 slots x 64K context; continuation adds 32K to the existing 32K prefix
start_server "$LOGS/server-quality-cont-coding.log" $PORT \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 131072 -np 2 -ngl 99 -fa on -fit off -cmoe --jinja || exit 1
echo "CONT_CODING start $(date -u +%FT%TZ)"
"$PY" "$SG/rerun_continue.py" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --family coding --items "$SG/items/rerun/coding25-caps.jsonl" \
  --raw "$SG/results/quality/coding25-32k-high.jsonl" \
  --out "$SG/results/quality-caps/cont-coding25-64k-high.jsonl" \
  --extra-tokens 32768 --concurrency 2 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --effort high --thinking on > "$LOGS/quality-cont-coding.eval.log" 2>&1
rc=$?; stop_server
echo "CONT_CODING done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/quality-cont-coding.eval.log")"
exit $rc
