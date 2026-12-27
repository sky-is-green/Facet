#!/usr/bin/env bash
set -uo pipefail
source /home/penis/Desktop/work/facet-finish/strong-gate/rerun_caps_common.sh
PORT=1344
# 2 slots x 64K context, max 64K generation, thinking high (same effort as original coding25)
start_server "$LOGS/server-quality-coding-caps.log" $PORT \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 131072 -np 2 -ngl 99 -fa on -fit off -cmoe --jinja || exit 1
echo "CODING_CAPS start $(date -u +%FT%TZ)"
"$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --family coding --items "$SG/items/rerun/coding25-caps.jsonl" \
  --out "$SG/results/quality-caps/coding25-caps-64k-high.jsonl" \
  --max-tokens 65536 --concurrency 2 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --effort high --thinking on > "$LOGS/quality-coding-caps.eval.log" 2>&1
rc=$?; stop_server
echo "CODING_CAPS done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/quality-coding-caps.eval.log")"
exit $rc
