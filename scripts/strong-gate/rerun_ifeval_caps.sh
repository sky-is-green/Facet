#!/usr/bin/env bash
set -uo pipefail
source /home/penis/Desktop/work/facet-finish/strong-gate/rerun_caps_common.sh
PORT=1345
start_server "$LOGS/server-quality-ifeval-caps.log" $PORT \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 16384 -np 2 -ngl 99 -fa on -t 8 \
  --spec-type none --jinja --reasoning off || exit 1
echo "IFEVAL_CAPS start $(date -u +%FT%TZ)"
/home/penis/Desktop/work/bench-2026-12/.venv-lm-eval/bin/python "$SG/rerun_ifeval_caps.py" \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --items "$SG/items/rerun/ifeval-capped-18.jsonl" \
  --out "$SG/results/quality-caps/ifeval-capped18-4096.jsonl" \
  --concurrency 2 --max-tokens 4096 > "$LOGS/quality-ifeval-caps.eval.log" 2>&1
rc=$?; stop_server
echo "IFEVAL_CAPS done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/quality-ifeval-caps.eval.log")"
exit $rc
