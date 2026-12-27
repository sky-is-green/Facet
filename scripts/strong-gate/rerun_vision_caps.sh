#!/usr/bin/env bash
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate; LOGS=$SG/logs/rerun
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
MMPROJ=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-mmproj-F16.gguf
PORT=1334
"$BIN" -m "$MODEL" --ple "$TABLE" --mmproj "$MMPROJ" --image-min-tokens 1024 \
  -c 8192 -np 1 -ngl 99 -fa on -fit off -t 8 --jinja --host 127.0.0.1 --port $PORT > "$LOGS/server-quality-vision-caps.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $SPID 2>/dev/null || { echo SERVER_DIED; tail -20 "$LOGS/server-quality-vision-caps.log"; exit 1; }
  sleep 1
done
echo "VISION_CAPS start $(date -u +%FT%TZ)"
"$PY" /home/penis/Desktop/qwen4-35b/facet-repo/scripts/vision150_eval.py \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --items "$SG/items/rerun/vision150-caps.jsonl" \
  --images "/home/penis/Desktop/work/scion/qwen 4/eval/vision150" \
  --out "$SG/results/quality-caps/vision150-mmmu-caps-4096.jsonl" --max-tokens 4096 --timeout 900 \
  > "$LOGS/quality-vision-caps.eval.log" 2>&1
rc=$?
echo "VISION_CAPS done rc=$rc $(date -u +%FT%TZ)"
tail -n 2 "$LOGS/quality-vision-caps.eval.log"
exit $rc
