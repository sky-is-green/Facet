#!/usr/bin/env bash
set -uo pipefail
source /home/penis/Desktop/work/facet-finish/strong-gate/rerun_caps_common.sh
PORT=1352
start_server "$LOGS/server-quality-cont-gpqa.log" $PORT \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 131072 -np 2 -ngl 99 -fa on -fit off -cmoe --jinja || exit 1
echo "CONT_GPQA start $(date -u +%FT%TZ)"
"$PY" "$SG/rerun_continue.py" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --family reasoning --items "$SG/items/rerun/gpqa-caps.jsonl" \
  --raw "$SG/results/quality/gpqa-diamond-32k-xhigh.jsonl" \
  --out "$SG/results/quality-caps/cont-gpqa-64k-xhigh.jsonl" \
  --extra-tokens 32768 --concurrency 2 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --effort xhigh --thinking on > "$LOGS/quality-cont-gpqa.eval.log" 2>&1
rc=$?; stop_server
echo "CONT_GPQA done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/quality-cont-gpqa.eval.log")"
exit $rc
