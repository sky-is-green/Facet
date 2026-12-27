#!/usr/bin/env bash
# shared functions for cap reruns on GPU1 (single card)
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0 MOE_EXPERT_CACHE_MIB=${MOE_EXPERT_CACHE_MIB:-6144}
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate
LOGS=$SG/logs/rerun
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
mkdir -p "$LOGS" "$SG/results/quality-caps"
SPID=""
cleanup_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
trap cleanup_server EXIT
start_server(){
  local log=$1 port=$2; shift 2
  "$BIN" "$@" --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
  SPID=$!
  local ok=0
  for i in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SPID" 2>/dev/null; then echo "SERVER_DIED log=$log"; tail -n 30 "$log"; return 1; fi
    sleep 1
  done
  [ "$ok" = 1 ] || { echo "SERVER_TIMEOUT log=$log"; tail -n 30 "$log"; return 1; }
}
stop_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
