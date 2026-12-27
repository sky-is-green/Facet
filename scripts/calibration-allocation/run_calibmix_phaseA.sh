#!/usr/bin/env bash
# Evaluate quality-calibmix: PPL 4 domains, full AIME-30 32K xhigh, IFEval 541 1024.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate
OUT=$ROOT/calibration/results; LOGS=$ROOT/calibration/logs
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
LP=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-perplexity
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
LMPY=/home/penis/Desktop/work/bench-2026-12/.venv-lm-eval/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
MODEL=$ROOT/calibration/quality-calibmix.gguf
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
run_ppl(){
 local name=$1 corpus=$2 chunks=$3
 echo "CM_PPL $name start $(date -u +%FT%TZ)"
 "$LP" -m "$MODEL" --ple "$TABLE" -f "$corpus" -c 512 -b 512 -ub 512 --chunks "$chunks" -ngl 99 -fa on > "$OUT/ppl-$name.log" 2>&1
 echo "CM_PPL $name done $(date -u +%FT%TZ) $(grep -a 'Final estimate' "$OUT/ppl-$name.log" | tail -1)"
}
run_ppl wikitext2-test "$ROOT/eval/corpus/wikitext2-test.txt" 200
run_ppl c4-val "$SG/corpora/c4-val-0p6mb.txt" 50
run_ppl gsm8k-train "$SG/corpora/gsm8k-train-0p5mb.txt" 50
run_ppl code-eval "$SG/corpora/code-eval-0p6mb.txt" 50
# AIME full 30
echo "CM_AIME start $(date -u +%FT%TZ)"
start_server "$LOGS/server-cm-aime.log" 1420 \
 -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 98304 -np 3 -ngl 99 -fa on -fit off --jinja || true
if curl -sf "http://127.0.0.1:1420/health" >/dev/null 2>&1; then
 "$PY" "$SG/rerun_hard_eval.py" --url "http://127.0.0.1:1420/v1/chat/completions" \
  --family reasoning --items "$SG/items/overthinking/aime30-full.jsonl" \
  --out "$OUT/aime30-full-32k-xhigh.jsonl" --max-tokens 32768 --concurrency 3 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --effort xhigh --thinking on \
  > "$LOGS/cm-aime.eval.log" 2>&1
 echo "CM_AIME done $(date -u +%FT%TZ) $(tail -n1 "$LOGS/cm-aime.eval.log")"
 stop_server
fi
# IFEval full 541, thinking off, 1024
echo "CM_IFEVAL start $(date -u +%FT%TZ)"
start_server "$LOGS/server-cm-ifeval.log" 1421 \
 -m "$MODEL" --ple "$TABLE" --lazy-mode auto -c 16384 -np 2 -ngl 99 -fa on -t 8 \
 --spec-type none --jinja --reasoning off || true
if curl -sf "http://127.0.0.1:1421/health" >/dev/null 2>&1; then
 "$LMPY" "$SG/rerun_ifeval_caps.py" --url "http://127.0.0.1:1421/v1/chat/completions" \
  --items "$SG/items/overthinking/ifeval-full.jsonl" --out "$OUT/ifeval-full-1024.jsonl" \
  --concurrency 2 --max-tokens 1024 > "$LOGS/cm-ifeval.eval.log" 2>&1
 echo "CM_IFEVAL done $(date -u +%FT%TZ) $(tail -n1 "$LOGS/cm-ifeval.eval.log")"
 stop_server
fi
echo "CM_PHASE_A_DONE $(date -u +%FT%TZ)"
