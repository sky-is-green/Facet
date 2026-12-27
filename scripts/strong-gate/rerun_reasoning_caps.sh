#!/usr/bin/env bash
set -uo pipefail
source /home/penis/Desktop/work/facet-finish/strong-gate/rerun_caps_common.sh
PORT=1343
# 2 slots x 96K context = 192K total KV (1.5x the original 2x64K run)
start_server "$LOGS/server-quality-reasoning-caps.log" $PORT \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 196608 -np 2 -ngl 99 -fa on -fit off -cmoe --jinja || exit 1
echo "REASONING_CAPS start $(date -u +%FT%TZ)"
"$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --family reasoning --items "$SG/items/rerun/reasoning100-caps.jsonl" \
  --out "$SG/results/quality-caps/reasoning100-caps-96k-xhigh.jsonl" \
  --max-tokens 98304 --concurrency 2 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --effort xhigh --thinking on > "$LOGS/quality-reasoning-caps.eval.log" 2>&1
rc=$?; stop_server
echo "REASONING_CAPS done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/quality-reasoning-caps.eval.log")"
exit $rc
