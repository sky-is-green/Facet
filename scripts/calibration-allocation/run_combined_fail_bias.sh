#!/usr/bin/env bash
# Quick combined test on previously failed quality items: quality-calibmix body
# + global lambda=2.0 overthinking marker logit bias (same 44 AIME+GPQA failure
# items and protocol as strong-gate/overthinking validation2). Full model on GPU1, no -cmoe.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
ROOT=/home/penis/Desktop/work/facet-finish; OUT=$ROOT/calibration/results; LOGS=$ROOT/calibration/logs/combined
SG=$ROOT/strong-gate
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/calibration/quality-calibmix.gguf
BIAS=$SG/overthinking/markers-bias-lambda2.0.json
AIME=$SG/items/quality-plus-fail/aime30-fails.jsonl
GPQA=$SG/items/quality-plus-fail/gpqa-fails.jsonl
mkdir -p "$OUT" "$LOGS"
SPID=""
cleanup(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
trap cleanup EXIT
start_server(){ local log=$1 port=$2; shift 2
  "$BIN" "$@" --host 127.0.0.1 --port "$port" > "$log" 2>&1 & SPID=$!
  local ok=0
  for i in $(seq 1 300); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$SPID" 2>/dev/null || { echo "SERVER_DIED $log"; tail -20 "$log"; return 1; }
    sleep 1
  done
  [ "$ok" = 1 ] || { echo "SERVER_TIMEOUT $log"; return 1; }
}
stop_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
run_set(){ local tag=$1 port=$2 items=$3 out=$4
  echo "COMBINED_${tag} start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$tag.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 98304 -np 3 -ngl 99 -fa on -fit off --jinja || return 1
  "$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --family reasoning --items "$items" --out "$OUT/$out" \
    --max-tokens 32768 --concurrency 3 --temperature 1.0 --top-p 0.95 --top-k 20 \
    --effort xhigh --thinking on --logit-bias-file "$BIAS" \
    > "$LOGS/$tag.eval.log" 2>&1
  local rc=$?; stop_server
  echo "COMBINED_${tag} done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/$tag.eval.log")"
  return $rc
}
run_set aime-fails 1441 "$AIME" combined-lam2-aime30-fails-32k.jsonl || true
run_set gpqa-fails 1442 "$GPQA" combined-lam2-gpqa-fails-32k.jsonl || true
echo "COMBINED_FAIL_BIAS_DONE $(date -u +%FT%TZ)"
