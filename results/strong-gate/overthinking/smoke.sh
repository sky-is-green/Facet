#!/usr/bin/env bash
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=6144
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate; LOGS=$SG/overthinking/logs
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
PORT=1391
"$BIN" -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 65536 -np 1 -ngl 99 -fa on -fit off -cmoe --jinja --host 127.0.0.1 --port $PORT > "$LOGS/server-smoke.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 300); do
 curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
 kill -0 $SPID 2>/dev/null || { echo SERVER_DIED; tail -20 "$LOGS/server-smoke.log"; exit 1; }
 sleep 1
done
rm -f "$SG/overthinking/results/smoke.jsonl"
"$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
 --items "$SG/overthinking/smoke-item.jsonl" --out "$SG/overthinking/results/smoke.jsonl" \
 --family reasoning --max-tokens 64 --concurrency 1 --temperature 1.0 --top-p 0.95 --top-k 20 \
 --effort xhigh --thinking on --logit-bias-file "$SG/overthinking/markers-bias-lambda1.0.json"
echo SMOKE_RC=$?
cat "$SG/overthinking/results/smoke.jsonl" | head -c 500; echo
