#!/usr/bin/env bash
# Test quality-plus (IQ3_XXS gate/up) only on items where released quality failed.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=4096
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate
OUT=$SG/results/quality-plus-fail
LOGS=$SG/logs/quality-plus
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
LMPY=/home/penis/Desktop/work/bench-2026-12/.venv-lm-eval/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$SG/quality-plus/quality-plus-IQ3_XXS-gateup-down.gguf
MMPROJ=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-mmproj-F16.gguf
VITEMS=$SG/items/quality-plus-fail/vision-fails.jsonl
IFE=$SG/items/quality-plus-fail/ifeval-fails.jsonl
mkdir -p "$OUT" "$LOGS"
SPID=""
cleanup(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
trap cleanup EXIT
start_server(){
  local log=$1 port=$2; shift 2
  "$BIN" "$@" --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
  SPID=$!
  local ok=0
  for i in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SPID" 2>/dev/null; then echo "SERVER_DIED log=$log"; tail -n 30 "$log"; return 1; fi
    sleep 1
  done
  [ "$ok" = 1 ] || { echo "SERVER_TIMEOUT log=$log"; tail -n 30 "$log"; return 1; }
}
stop_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
run_ifeval(){
  local port=1381
  echo "PLUS_IFEVAL start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-plus-ifeval.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 16384 -np 2 -ngl 99 -fa on -t 8 \
    --spec-type none --jinja --reasoning off || return 1
  "$LMPY" "$SG/rerun_ifeval_caps.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --items "$IFE" --out "$OUT/ifeval-fails-4096.jsonl" --concurrency 2 --max-tokens 4096 \
    > "$LOGS/plus-ifeval.eval.log" 2>&1
  local rc=$?; stop_server
  echo "PLUS_IFEVAL done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/plus-ifeval.eval.log")"
  return $rc
}
run_vision(){
  local port=1382
  echo "PLUS_VISION start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-plus-vision.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --mmproj "$MMPROJ" --image-min-tokens 1024 \
    -c 8192 -np 1 -ngl 99 -fa on -fit off -t 8 --jinja || return 1
  "$PY" /home/penis/Desktop/qwen4-35b/facet-repo/scripts/vision150_eval.py \
    --url "http://127.0.0.1:$port/v1/chat/completions" \
    --items "$VITEMS" --images "/home/penis/Desktop/work/scion/qwen 4/eval/vision150" \
    --out "$OUT/vision-fails-4096.jsonl" --max-tokens 4096 --timeout 900 \
    > "$LOGS/plus-vision.eval.log" 2>&1
  local rc=$?; stop_server
  echo "PLUS_VISION done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/plus-vision.eval.log")"
  return $rc
}
run_reason_phase(){
  local tag=$1 port=$2 ctx=$3 conc=$4 items=$5 out=$6 maxnew=$7
  echo "PLUS_$tag start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-plus-$tag.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c "$ctx" -np "$conc" -ngl 99 -fa on -fit off -cmoe --jinja || return 1
  "$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --family reasoning --items "$items" --out "$OUT/$out" \
    --max-tokens "$maxnew" --concurrency "$conc" --temperature 1.0 --top-p 0.95 --top-k 20 \
    --effort xhigh --thinking on > "$LOGS/plus-$tag.eval.log" 2>&1
  local rc=$?; stop_server
  echo "PLUS_$tag done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/plus-$tag.eval.log")"
  return $rc
}

run_tools(){
  local port=1386
  echo "PLUS_TOOLS start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-plus-tools.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 32768 -np 1 -ngl 99 -fa on -fit off --jinja || return 1
  "$PY" /home/penis/Desktop/qwen4-35b/facet-repo/scripts/qwen4-hard-eval.py \
    --url "http://127.0.0.1:$port/v1/chat/completions" \
    --items "$SG/items/quality-plus-fail/tools-fails.jsonl" \
    --family tools --max-tokens 16384 --concurrency 1 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --effort high --thinking on \
    --out "$OUT/tools-fails.jsonl" > "$LOGS/plus-tools.eval.log" 2>&1
  local rc=$?; stop_server
  echo "PLUS_TOOLS done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/plus-tools.eval.log")"
  return $rc
}
run_coding(){
  local port=1387
  echo "PLUS_CODING start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-plus-coding.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 65536 -np 1 -ngl 99 -fa on -fit off --jinja || return 1
  "$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --family coding --items "$SG/items/quality-plus-fail/coding25-fails.jsonl" \
    --out "$OUT/coding25-fails-32k-high.jsonl" \
    --max-tokens 32768 --concurrency 1 --temperature 1.0 --top-p 0.95 --top-k 20 \
    --effort high --thinking on > "$LOGS/plus-coding.eval.log" 2>&1
  local rc=$?; stop_server
  echo "PLUS_CODING done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/plus-coding.eval.log")"
  return $rc
}

run_ifeval || true
run_vision || true
run_tools || true
run_coding || true
run_reason_phase aime-gpqa 1383 131072 2 "$SG/items/quality-plus-fail/aime-gpqa-fails.jsonl" aime-gpqa-fails-64k-xhigh.jsonl 65536 || true
# reasoning failures: try 96K with 2 slots; fall back to one slot 96K if memory refuses.
run_reason_phase reasoning 1384 196608 2 "$SG/items/quality-plus-fail/reasoning100-fails.jsonl" reasoning-fails-96k-xhigh.jsonl 98304 || {
  echo "FALLBACK reasoning one-slot 96K"
  run_reason_phase reasoning1 1385 98304 1 "$SG/items/quality-plus-fail/reasoning100-fails.jsonl" reasoning-fails-96k-xhigh.jsonl 98304 || true
}
echo "PLUS_FAIL_DONE $(date -u +%FT%TZ)"
