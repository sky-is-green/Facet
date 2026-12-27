#!/usr/bin/env bash
# Run 100-item reasoning confirm at 64K cap xhigh for one arm.
set -uo pipefail
ARM=${1:?arm}
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=6144
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate; OUT=$SG/results; LOGS=$SG/logs
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
EVAL=/home/penis/Desktop/qwen4-35b/facet-repo/scripts/qwen4-hard-eval.py
declare -A MODELS=(
  [small]=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf
  [quality]=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
)
MODEL=${MODELS[$ARM]:?bad arm}; PORT=1322
LOG=$LOGS/server-$ARM-reason100-64k.log
"$BIN" -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 131072 -np 2 -ngl 99 -fa on -fit off -cmoe --jinja --host 127.0.0.1 --port $PORT > "$LOG" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $SPID 2>/dev/null || { echo SERVER_DIED; tail -n 20 "$LOG"; exit 1; }
  sleep 1
done
echo "REASON100 $ARM start $(date -u +%FT%TZ)"
"$PY" "$EVAL" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --family reasoning --limit 100 --max-tokens 65536 --concurrency 2 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --effort xhigh --thinking on \
  --out "$OUT/$ARM/reasoning100-64k-xhigh.jsonl" > "$LOGS/$ARM-reason100-64k.eval.log" 2>&1
rc=$?
echo "REASON100 $ARM done rc=$rc $(tail -n1 "$LOGS/$ARM-reason100-64k.eval.log" | cut -c1-160)"
exit $rc
