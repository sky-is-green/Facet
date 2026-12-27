#!/usr/bin/env bash
# Cap extensions for quality-calibmix phase A: IFEval 1024->4096 fresh reruns
# for its capped items, then AIME-30 32K->64K exact-prefix continuations.
# Full model stays on GPU1; no -cmoe.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
ROOT=/home/penis/Desktop/work/facet-finish; OUT=$ROOT/calibration/results; LOGS=$ROOT/calibration/logs
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
LMPY=/home/penis/Desktop/work/bench-2026-12/.venv-lm-eval/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/calibration/quality-calibmix.gguf
SPID=""
cleanup(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
trap cleanup EXIT
start_server(){ local log=$1 port=$2; shift 2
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
echo "CM_IFEVAL_CAPS start $(date -u +%FT%TZ)"
start_server "$LOGS/server-cm-ifeval-caps.log" 1431 \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 16384 -np 2 -ngl 99 -fa on -t 8 \
  --spec-type none --jinja --reasoning off || exit 1
"$LMPY" "$ROOT/strong-gate/rerun_ifeval_caps.py" --url "http://127.0.0.1:1431/v1/chat/completions" \
  --items "$ROOT/calibration/items/ifeval-calibmix-caps.jsonl" \
  --out "$OUT/ifeval-caps-4096.jsonl" --concurrency 2 --max-tokens 4096 \
  > "$LOGS/cm-ifeval-caps.eval.log" 2>&1
echo "CM_IFEVAL_CAPS done rc=$? $(date -u +%FT%TZ) $(tail -n1 "$LOGS/cm-ifeval-caps.eval.log")"
stop_server
echo "CM_AIME_CONT start $(date -u +%FT%TZ)"
start_server "$LOGS/server-cm-aime-cont.log" 1432 \
  -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 73728 -np 1 -ngl 99 -fa on -fit off --jinja || exit 1
"$PY" "$ROOT/strong-gate/rerun_continue.py" --url "http://127.0.0.1:1432/v1/chat/completions" \
  --family reasoning --items "$ROOT/calibration/items/aime30-calibmix-caps.jsonl" \
  --raw "$OUT/aime30-full-32k-xhigh.jsonl" --out "$OUT/aime-cont-64k-xhigh.jsonl" \
  --extra-tokens 32768 --concurrency 1 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --effort xhigh --thinking on > "$LOGS/cm-aime-cont.eval.log" 2>&1
echo "CM_AIME_CONT done rc=$? $(date -u +%FT%TZ) $(tail -n1 "$LOGS/cm-aime-cont.eval.log")"
stop_server
echo "CM_CAPS_DONE $(date -u +%FT%TZ)"
