#!/usr/bin/env bash
# Validate overthinking bias outside the selected pilot items:
# full AIME-30 control vs lambda=2.0 (32K), IFEval full 541 lambda=2.0 (1024),
# GPQA 37 quality-fail items control vs lambda=2.0 (32K).
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=6144
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate; LOGS=$SG/overthinking/logs; OUT=$SG/overthinking/results
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
LMPY=/home/penis/Desktop/work/bench-2026-12/.venv-lm-eval/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
LAM2=$SG/overthinking/markers-bias-lambda2.0.json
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
run_reason(){
 local tag=$1 port=$2 ctx=$3 items=$4 out=$5 bias=$6
 echo "OT2_${tag} start $(date -u +%FT%TZ)"
 start_server "$LOGS/server-v2-$tag.log" "$port" \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c "$ctx" -np 3 -ngl 99 -fa on -fit off --jinja || return 1
 local bargs=(); [ -n "$bias" ] && bargs=(--logit-bias-file "$bias")
 "$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
  --family reasoning --items "$items" --out "$OUT/$out" --max-tokens 32768 --concurrency 3 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --effort xhigh --thinking on "${bargs[@]}" \
  > "$LOGS/v2-$tag.eval.log" 2>&1
 local rc=$?; stop_server
 echo "OT2_${tag} done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/v2-$tag.eval.log")"
 return $rc
}
run_ifeval(){
 local port=1400
 echo "OT2_ifeval-lam2 start $(date -u +%FT%TZ)"
 start_server "$LOGS/server-v2-ifeval.log" "$port" \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 16384 -np 2 -ngl 99 -fa on -t 8 \
  --spec-type none --jinja --reasoning off || return 1
 "$LMPY" "$SG/rerun_ifeval_caps.py" --url "http://127.0.0.1:$port/v1/chat/completions" \
  --items "$SG/items/overthinking/ifeval-full.jsonl" --out "$OUT/quality-ot-lam2-ifeval-full-1024.jsonl" \
  --concurrency 2 --max-tokens 1024 --logit-bias-file "$LAM2" \
  > "$LOGS/v2-ifeval-lam2.eval.log" 2>&1
 local rc=$?; stop_server
 echo "OT2_ifeval-lam2 done rc=$rc $(date -u +%FT%TZ) $(tail -n1 "$LOGS/v2-ifeval-lam2.eval.log")"
 return $rc
}
run_reason aime-ctrl 1398 98304 "$SG/items/overthinking/aime30-full.jsonl" quality-ot-ctrl-aime30-full-32k.jsonl "" || true
run_reason aime-lam2 1399 98304 "$SG/items/overthinking/aime30-full.jsonl" quality-ot-lam2-aime30-full-32k.jsonl "$LAM2" || true
run_ifeval || true
run_reason gpqa-ctrl 1401 98304 "$SG/items/quality-plus-fail/gpqa-fails.jsonl" quality-ot-ctrl-gpqa-fails-32k.jsonl "" || true
run_reason gpqa-lam2 1402 98304 "$SG/items/quality-plus-fail/gpqa-fails.jsonl" quality-ot-lam2-gpqa-fails-32k.jsonl "$LAM2" || true
echo "OT_VALIDATION2_DONE $(date -u +%FT%TZ)"
