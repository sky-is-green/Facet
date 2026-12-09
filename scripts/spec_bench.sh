#!/bin/bash
# Fixed-prompt MTP speculative-decoding A/B. Usage: spec_bench.sh MODEL TAG NMAX N_PREDICT
set -euo pipefail
MODEL=${1:?model}
TAG=${2:?tag}
NMAX=${3:-3}
NP=${4:-128}
PORT=${PORT:-1241}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN=${BIN:-$ROOT/scion-llama.cpp-qwen4/build-hip-qwen4/bin/llama-server}
TABLE=${TABLE:-$ROOT/models-qwen4/Facet-Qwen4-35B-A4B-PLE-Q4G128.gguf}
[ -x "$BIN" ] || { echo "llama-server not found; set BIN=/path/to/llama-server" >&2; exit 2; }
[ -f "$TABLE" ] || { echo "PLE table not found; set TABLE=/path/to/ple-table.gguf" >&2; exit 2; }
LOG=$ROOT/results/spec-${TAG}-n${NMAX}-${NP}.log
OUT=$ROOT/results/spec-${TAG}-n${NMAX}-${NP}.json
PROMPT=${PROMPT:-'Write a detailed explanation of how a modern compiler optimizes a loop nest. Cover dependence analysis, tiling, vectorization, and the trade-offs between register pressure and parallelism.'}

export HIP_VISIBLE_DEVICES=1
PLE_ARG=()
if [ "${NO_PLE:-0}" != "1" ]; then PLE_ARG=(--ple "$TABLE"); fi
"$BIN" -m "$MODEL" "${PLE_ARG[@]}" -c 4096 -np 1 --host 127.0.0.1 --port "$PORT" \
  -ngl 99 -fa on --spec-type draft-mtp --spec-draft-n-max "$NMAX" -lv 3 > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 $SRV 2>/dev/null; then echo "server died"; tail -20 "$LOG"; exit 1; fi
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/completion" \
  -d "{\"prompt\":\"$PROMPT\",\"n_predict\":$NP,\"temperature\":0,\"top_k\":1,\"stream\":false,\"cache_prompt\":false}" > "$OUT"
kill $SRV 2>/dev/null || true
wait $SRV 2>/dev/null || true
python3 - "$LOG" "$OUT" "$TAG" "$NMAX" "$NP" <<'PY'
import json, re, sys
log, out, tag, nmax, npred = sys.argv[1:]
txt = open(log).read()
acc = re.findall(r'draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)', txt)
ev = re.findall(r'eval time =\s*([\d.]+) ms /\s*(\d+) tokens', txt)
pe = re.findall(r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens', txt)
tj = json.load(open(out)).get('timings', {})
print(f'{tag} n={nmax} np={npred}: acceptance={acc[-1] if acc else "?"} eval_ms={ev[-1] if ev else "?"} prompt={pe[-1] if pe else "?"} '
      f'json_pred_ms={tj.get("predicted_ms")} json_pred_n={tj.get("predicted_n")} tps={tj.get("predicted_per_second")}')
PY
