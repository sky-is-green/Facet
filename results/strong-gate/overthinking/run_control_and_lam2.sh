#!/usr/bin/env bash
# Control (no bias) and lambda=2.0 on the same 19 quality failure items as pilot1.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=6144
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate; LOGS=$SG/overthinking/logs; OUT=$SG/overthinking/results
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
SPID=""
cleanup(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
trap cleanup EXIT
start_server(){
 local log=$1 port=$2; shift 2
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
run_phase(){
 local tag=$1 port=$2 ctx=$3 np=$4 maxtok=$5 conc=$6 items=$7 out=$8 bias=$9
 echo "OT_${tag} start $(date -u +%FT%TZ)"
 local extra=(); [ "$tag" = "reasoning" ] && extra=(-cmoe)
 start_server "$LOGS/server-$tag.log" "$port" \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c "$ctx" -np "$np" -ngl 99 -fa on -fit off "${extra[@]}" --jinja || return 1
 local bargs=(); [ -n "$bias" ] && bargs=(--logit-bias-file "$bias")
 "$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
  --family reasoning --items "$items" --out "$OUT/$out" \
  --max-tokens "$maxtok" --concurrency "$conc" --temperature 1.0 --top-p 0.95 --top-k 20 \
  --effort xhigh --thinking on "${bargs[@]}" > "$LOGS/$tag.eval.log" 2>&1
 local rc=$?; stop_server
 echo "OT_${tag} done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/$tag.eval.log")"
 return $rc
}
AIME="$SG/items/quality-plus-fail/aime30-fails.jsonl"
REAS="$SG/items/quality-plus-fail/reasoning100-fails.jsonl"
# control no bias
run_phase control-aime30 1394 98304 3 32768 3 "$AIME" quality-ot-ctrl-aime30-32k.jsonl "" || true
run_phase control-reasoning 1395 131072 2 65536 2 "$REAS" quality-ot-ctrl-reasoning100-64k.jsonl "" || true
# lambda 2.0
run_phase lam2-aime30 1396 98304 3 32768 3 "$AIME" quality-ot-lam2-aime30-32k.jsonl "$SG/overthinking/markers-bias-lambda2.0.json" || true
run_phase lam2-reasoning 1397 131072 2 65536 2 "$REAS" quality-ot-lam2-reasoning100-64k.jsonl "$SG/overthinking/markers-bias-lambda2.0.json" || true
echo "OT_CONTROL_LAM2_DONE $(date -u +%FT%TZ)"
