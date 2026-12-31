#!/usr/bin/env bash
# Rerun D3 IFEval strict-failure capped items (1024 -> 4096) on Strata, thinking off.
set -uo pipefail
ROOT=/home/penis/Desktop/work/facet-capability
D3=$ROOT/strata-small-d1
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
LMPY=/home/penis/Desktop/work/bench-2026-12/.venv-lm-eval/bin/python
SERVER=/home/penis/Desktop/work/strata/terminal/serve/server.py
PORT=8150
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib
mkdir -p "$D3/results/caps" "$D3/logs"
"$PY" "$SERVER" --engine strata --config "$D3/config-small-d1-ifeval.json" --port "$PORT" > "$D3/logs/cap-ifeval-server.out" 2>&1 &
SPID=$!
cleanup(){ kill -TERM $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "READY ${i}s"; break; fi
  if ! kill -0 $SPID 2>/dev/null; then echo DIED; tail -40 "$D3/logs/cap-ifeval-server.out"; exit 1; fi
  sleep 1
done
"$LMPY" /home/penis/Desktop/work/facet-finish/strong-gate/rerun_ifeval_caps.py \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --items "$D3/results/ifeval-capped-strictfail-items.jsonl" \
  --out "$D3/results/caps/ifeval-caps-4096.jsonl" \
  --concurrency 1 --max-tokens 4096 > "$D3/logs/ifeval-caps.eval.log" 2>&1
rc=$?
echo "IFEval caps rc=$rc"
tail -5 "$D3/logs/ifeval-caps.eval.log"
