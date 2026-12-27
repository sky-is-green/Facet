#!/usr/bin/env bash
# Overthinking logit-bias pilot on quality failure set: AIME-30 failures (7)
# at native 32K cap, then reasoning100 failures (12) at native 64K cap.
# lambda=1.0 (negative bias -1.0 on 49 Qwen4 single-token markers; _recheck skipped).
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=6144
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate
LOGS=$SG/overthinking/logs
OUT=$SG/overthinking/results
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
BIAS=$SG/overthinking/markers-bias-lambda1.0.json
mkdir -p "$LOGS" "$OUT"
SPID=""
cleanup(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
trap cleanup EXIT
start_server(){
 local log=$1 port=$2; shift 2
 "$BIN" "$@" --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
 SPID=$!
 local ok=0
 for i in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 "$SPID" 2>/dev/null || { echo "SERVER_DIED log=$log"; tail -20 "$log"; return 1; }
  sleep 1
 done
 [ "$ok" = 1 ] || { echo "SERVER_TIMEOUT log=$log"; tail -20 "$log"; return 1; }
}
stop_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
run_phase(){
 local tag=$1 port=$2 ctx=$3 np=$4 maxtok=$5 conc=$6 items=$7 out=$8
 echo "OT_${tag} start $(date -u +%FT%TZ)"
 local extra=()
 [ "$tag" = "reasoning" ] && extra=(-cmoe)
 start_server "$LOGS/server-$tag.log" "$port" \
   -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c "$ctx" -np "$np" -ngl 99 -fa on -fit off "${extra[@]}" --jinja || return 1
 "$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
   --family reasoning --items "$items" --out "$OUT/$out" \
   --max-tokens "$maxtok" --concurrency "$conc" --temperature 1.0 --top-p 0.95 --top-k 20 \
   --effort xhigh --thinking on --logit-bias-file "$BIAS" > "$LOGS/$tag.eval.log" 2>&1
 local rc=$?; stop_server
 echo "OT_${tag} done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/$tag.eval.log")"
 return $rc
}
run_phase aime30 1392 98304 3 32768 3 "$SG/items/quality-plus-fail/aime30-fails.jsonl" quality-ot-lam1-aime30-32k.jsonl || true
run_phase reasoning100 1393 131072 2 65536 2 "$SG/items/quality-plus-fail/reasoning100-fails.jsonl" quality-ot-lam1-reasoning100-64k.jsonl || true
echo "OT_PILOT1_DONE $(date -u +%FT%TZ)"
