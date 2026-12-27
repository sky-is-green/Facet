#!/usr/bin/env bash
# Diagnostic cap/correction reruns for the released small arm.
set -uo pipefail
ARM=small
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=6144
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate
OUT=$SG/results/${ARM}-caps
LOGS=$SG/logs/rerun
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
LMPY=/home/penis/Desktop/work/bench-2026-12/.venv-lm-eval/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
case "$ARM" in
  small) MODEL=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf; MMPROJ=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-mmproj-F16.gguf;;
  *) echo "bad arm $ARM"; exit 2;;
esac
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
run_cont(){
  local tag=$1 port=$2 ctx=$3 items=$4 raw=$5 out=$6 extra=$7 conc=$8 effort=$9 family=${10}
  echo "CONT_${tag} $ARM start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$ARM-cont-$tag.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c "$ctx" -np "$conc" -ngl 99 -fa on -fit off -cmoe --jinja || { echo "SKIP $tag (server)"; return 1; }
  "$PY" "$SG/rerun_continue.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --family "$family" --items "$items" --raw "$raw" --out "$OUT/$out" \
    --extra-tokens "$extra" --concurrency "$conc" --temperature 1.0 --top-p 0.95 --top-k 20 \
    --effort "$effort" --thinking on > "$LOGS/$ARM-cont-$tag.eval.log" 2>&1
  local rc=$?; stop_server
  echo "CONT_${tag} $ARM done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/$ARM-cont-$tag.eval.log")"
  return $rc
}
run_vision(){
  local tag=vision port=1371
  local vitems=$SG/items/rerun/$ARM/vision-caps.jsonl
  echo "VISION_CAPS $ARM start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$ARM-vision-caps.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --mmproj "$MMPROJ" --image-min-tokens 1024 \
    -c 8192 -np 1 -ngl 99 -fa on -fit off -t 8 --jinja || { echo "SKIP vision (server)"; return 1; }
  "$PY" /home/penis/Desktop/qwen4-35b/facet-repo/scripts/vision150_eval.py \
    --url "http://127.0.0.1:$port/v1/chat/completions" \
    --items "$vitems" --images "/home/penis/Desktop/work/scion/qwen 4/eval/vision150" \
    --out "$OUT/vision-caps-4096.jsonl" --max-tokens 4096 --timeout 900 \
    > "$LOGS/$ARM-vision-caps.eval.log" 2>&1
  local rc=$?; stop_server
  echo "VISION_CAPS $ARM done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/$ARM-vision-caps.eval.log")"
  return $rc
}
run_ifeval(){
  local port=1372
  local iitems=$SG/items/rerun/$ARM/ifeval-caps.jsonl
  echo "IFEVAL_CAPS $ARM start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$ARM-ifeval-caps.log" "$port" \
    -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 16384 -np 2 -ngl 99 -fa on -t 8 \
    --spec-type none --jinja --reasoning off || { echo "SKIP ifeval (server)"; return 1; }
  "$LMPY" "$SG/rerun_ifeval_caps.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --items "$iitems" --out "$OUT/ifeval-caps-4096.jsonl" --concurrency 2 --max-tokens 4096 \
    > "$LOGS/$ARM-ifeval-caps.eval.log" 2>&1
  local rc=$?; stop_server
  echo "IFEVAL_CAPS $ARM done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/$ARM-ifeval-caps.eval.log")"
  return $rc
}
# phase order: cheap text first, then heavier; failures do not abort the rest.
run_cont aime-math 1373 131072 "$SG/items/rerun/$ARM/aime-math-caps.jsonl" "$SG/items/rerun/$ARM/aime-math-capped-original.jsonl" cont-aime-math-64k-xhigh.jsonl 32768 2 xhigh reasoning || true
run_ifeval || true
run_cont coding 1374 131072 "$SG/items/rerun/$ARM/coding25-caps.jsonl" "$SG/results/$ARM/coding25-32k-high.jsonl" cont-coding25-64k-high.jsonl 32768 2 high coding || true
run_cont gpqa 1375 131072 "$SG/items/rerun/$ARM/gpqa-caps.jsonl" "$SG/results/$ARM/gpqa-diamond-32k-xhigh.jsonl" cont-gpqa-64k-xhigh.jsonl 32768 2 xhigh reasoning || true
run_cont reasoning 1376 196608 "$SG/items/rerun/$ARM/reasoning100-caps.jsonl" "$SG/results/$ARM/reasoning100-64k-xhigh.jsonl" cont-reasoning100-96k-xhigh.jsonl 32768 2 xhigh reasoning || true
echo "ARM_CORRECTION_DONE $ARM $(date -u +%FT%TZ)"
