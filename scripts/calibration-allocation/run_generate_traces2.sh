#!/usr/bin/env bash
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=6144
ROOT=/home/penis/Desktop/work/facet-finish; SG=$ROOT/strong-gate
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$SG/quality-plus/quality-plus-IQ3_XXS-gateup-down.gguf
PORT=1411
"$BIN" -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 8192 -np 2 -ngl 99 -fa on -fit off -cmoe --jinja --host 127.0.0.1 --port $PORT > calibration/logs/server-gen2.log 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 300); do
 curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
 kill -0 $SPID 2>/dev/null || { echo SERVER_DIED; tail -30 calibration/logs/server-gen2.log; exit 1; }
 sleep 1
done
echo "CAL_TRACE_GEN2 start $(date -u +%FT%TZ)"
"$PY" calibration/generate_self_traces.py --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --items calibration/prompts2.jsonl --out calibration/self_traces2.jsonl \
  --concurrency 2 --max-tokens 2048 --temperature 0.8 --top-p 0.95 --top-k 20 --effort xhigh \
  > calibration/logs/generate2.log 2>&1
rc=$?
echo "CAL_TRACE_GEN2 done rc=$rc $(date -u +%FT%TZ) $(tail -n1 calibration/logs/generate2.log)"
exit $rc
