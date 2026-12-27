#!/usr/bin/env bash
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate; OUT=$SG/results/quality-scaled; LOGS=$SG/logs/rerun
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
VEVAL=/home/penis/Desktop/qwen4-35b/facet-repo/scripts/vision150_eval.py
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/models/Facet/candidates/Facet-Qwen4-35B-A4B-quality-MTP-Q4K.gguf
MMPROJ=$ROOT/models/Facet/candidates/Facet-Qwen4-35B-A4B-mmproj-Q8_0.gguf
VITEMS=/home/penis/Desktop/qwen4-35b/facet-repo/eval/vision150/items.jsonl
IMAGES="/home/penis/Desktop/work/scion/qwen 4/eval/vision150"
PORT=1361
"$BIN" -m "$MODEL" --ple "$TABLE" --mmproj "$MMPROJ" --image-min-tokens 1024 \
  -c 8192 -np 1 -ngl 99 -fa on -fit off -t 8 --jinja --host 127.0.0.1 --port $PORT \
  > "$LOGS/server-quality-scaled-vision.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $SPID 2>/dev/null || { echo SERVER_DIED; tail -20 "$LOGS/server-quality-scaled-vision.log"; exit 1; }
  sleep 1
done
echo "SCALED_VISION_1024 start $(date -u +%FT%TZ)"
"$PY" "$VEVAL" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --items "$VITEMS" --images "$IMAGES" --out "$OUT/vision150-1024.jsonl" \
  --max-tokens 1024 --timeout 900 > "$LOGS/quality-scaled-vision-1024.eval.log" 2>&1
rc1=$?
echo "SCALED_VISION_1024 done rc=$rc1 $(date -u +%FT%TZ)"
# extract cap ids from this run
"$PY" - <<'PY'
import json
from pathlib import Path
rows=[json.loads(l) for l in open('results/quality-scaled/vision150-1024.jsonl')]
ids=[r['id'] for r in rows if r.get('finish_reason')=='length']
items=[json.loads(l) for l in open('/home/penis/Desktop/qwen4-35b/facet-repo/eval/vision150/items.jsonl')]
by={r['id']:r for r in items}
Path('items/rerun/vision150-scaled-caps.jsonl').write_text('\n'.join(json.dumps(by[i],ensure_ascii=False) for i in ids)+'\n')
print('scaled caps',len(ids),ids)
PY
echo "SCALED_VISION_4096 start $(date -u +%FT%TZ)"
"$PY" "$VEVAL" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --items "$SG/items/rerun/vision150-scaled-caps.jsonl" --images "$IMAGES" \
  --out "$OUT/vision150-caps-4096.jsonl" --max-tokens 4096 --timeout 900 \
  > "$LOGS/quality-scaled-vision-4096.eval.log" 2>&1
rc2=$?
kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true; SPID=""
echo "SCALED_VISION_4096 done rc=$rc2 $(date -u +%FT%TZ)"
exit $((rc1||rc2))
