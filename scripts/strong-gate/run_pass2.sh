#!/usr/bin/env bash
# Stronger evaluation gate, pass 2: MATH-500 100-item subset, GPQA-Diamond,
# 100-item reasoning 64K, coding-25. Sequential on GPU1.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate
OUT=$SG/results
LOGS=$SG/logs
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
EVAL=/home/penis/Desktop/qwen4-35b/facet-repo/scripts/qwen4-hard-eval.py
declare -A MODELS=(
  [small]=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf
  [quality]=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
)
SPID=""
cleanup_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
trap 'cleanup_server' EXIT
start_server(){
  local log=$1 port=$2; shift 2
  "$BIN" "$@" --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
  SPID=$!
  local ok=0
  for i in $(seq 1 300); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { ok=1; break; }
    if ! kill -0 "$SPID" 2>/dev/null; then echo "SERVER_DIED log=$log"; tail -n 20 "$log"; return 1; fi
    sleep 1
  done
  [ "$ok" = 1 ] || { echo "SERVER_TIMEOUT log=$log"; tail -n 20 "$log"; return 1; }
}
stop_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }

run_eval32(){
  local arm=$1 tag=$2 items=$3 limit=$4
  local port=1321 out=$OUT/$arm/$tag.jsonl
  echo "$tag $arm start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$arm-$tag.log" $port \
    -m "${MODELS[$arm]}" --ple "$TABLE" --lazy-mode auto -c 98304 -np 3 -ngl 99 -fa on -fit off --jinja || return 1
  local extra=(); [ "$limit" -gt 0 ] && extra=(--limit "$limit")
  "$PY" "$EVAL" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --items "$items" --family reasoning --max-tokens 32768 --concurrency 3 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --effort xhigh --thinking on \
    "${extra[@]}" --out "$out" > "$LOGS/$arm-$tag.eval.log" 2>&1
  local rc=$?; stop_server
  echo "$tag $arm done rc=$rc $(tail -n1 "$LOGS/$arm-$tag.eval.log" | cut -c1-160)"
  return $rc
}

run_reason100_64k(){
  local arm=$1 port=1322 out=$OUT/$1/reasoning100-64k-xhigh.jsonl
  echo "reason100-64k $arm start $(date -u +%FT%TZ)"
  # 2 slots x 64K context to keep f16 KV + quality body on 20 GB
  start_server "$LOGS/server-$arm-reason100-64k.log" $port \
    -m "${MODELS[$arm]}" --ple "$TABLE" --lazy-mode auto -c 131072 -np 2 -ngl 99 -fa on -fit off --jinja || return 1
  "$PY" "$EVAL" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --family reasoning --limit 100 --max-tokens 65536 --concurrency 2 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --effort xhigh --thinking on \
    --out "$out" > "$LOGS/$arm-reason100-64k.eval.log" 2>&1
  local rc=$?; stop_server
  echo "reason100-64k $arm done rc=$rc $(tail -n1 "$LOGS/$arm-reason100-64k.eval.log" | cut -c1-160)"
  return $rc
}

run_coding25(){
  local arm=$1 port=1323 out=$OUT/$1/coding25-32k-high.jsonl
  echo "coding25 $arm start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$arm-coding25.log" $port \
    -m "${MODELS[$arm]}" --ple "$TABLE" --lazy-mode auto -c 65536 -np 1 -ngl 99 -fa on -fit off --jinja || return 1
  "$PY" "$EVAL" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --items "$SG/items/coding-25.jsonl" --family coding --max-tokens 32768 --concurrency 1 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --effort high --thinking on \
    --out "$out" > "$LOGS/$arm-coding25.eval.log" 2>&1
  local rc=$?; stop_server
  echo "coding25 $arm done rc=$rc $(tail -n1 "$LOGS/$arm-coding25.eval.log" | cut -c1-160)"
  return $rc
}

for arm in small quality; do
  run_eval32 "$arm" math500-100-32k-xhigh "$SG/items/math500-100.jsonl" 0 || echo "FAIL MATH100 $arm"
done
for arm in small quality; do
  run_eval32 "$arm" gpqa-diamond-32k-xhigh "$SG/items/gpqa-diamond.jsonl" 0 || echo "FAIL GPQA $arm"
done
for arm in small quality; do
  run_coding25 "$arm" || echo "FAIL CODING25 $arm"
done
for arm in small quality; do
  run_reason100_64k "$arm" || echo "FAIL REASON100-64K $arm"
done
echo "PASS2_ALL_DONE $(date -u +%FT%TZ)"
