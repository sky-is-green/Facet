#!/usr/bin/env bash
# Stronger evaluation gate, pass 1: distribution PPL, AIME-30 xhigh 32K,
# IFEval, tools100, quality Vision150. Sequential on GPU1.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
ROOT=/home/penis/Desktop/work/facet-finish
SG=$ROOT/strong-gate
OUT=$SG/results
LOGS=$SG/logs
BIN=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-server
LP=$ROOT/../loom-scion-absorb/build-hip-release/bin/llama-perplexity
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
TABLE=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
EVAL=/home/penis/Desktop/qwen4-35b/facet-repo/scripts/qwen4-hard-eval.py
VEVAL=/home/penis/Desktop/qwen4-35b/facet-repo/scripts/vision150_eval.py
LMWRAP=/home/penis/Desktop/work/bench-2026-12
LMEVAL=$LMWRAP/.venv-lm-eval/bin/lm-eval
TOKENIZER=$LMWRAP/tokenizer-qwen4
MMPROJ=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-mmproj-F16.gguf
IMAGES="/home/penis/Desktop/work/scion/qwen 4/eval/vision150"
VITEMS=/home/penis/Desktop/qwen4-35b/facet-repo/eval/vision150/items.jsonl
declare -A MODELS=(
  [small]=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf
  [quality]=$ROOT/models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
)
SPID=""
cleanup_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }
trap 'cleanup_server' EXIT
start_server(){ # log port then args
  local log=$1 port=$2; shift 2
  "$BIN" "$@" --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
  SPID=$!
  local ok=0
  for i in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SPID" 2>/dev/null; then echo "SERVER_DIED log=$log"; tail -n 20 "$log"; return 1; fi
    sleep 1
  done
  [ "$ok" = 1 ] || { echo "SERVER_TIMEOUT log=$log"; tail -n 20 "$log"; return 1; }
}
stop_server(){ if [ -n "${SPID:-}" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=""; fi; }

run_ppl(){
  local arm=$1 name=$2 corpus=$3 chunks=$4
  local model=${MODELS[$arm]} log=$OUT/$arm/ppl-$name.log
  echo "PPL $arm $name chunks=$chunks $(date -u +%FT%TZ)"
  "$LP" -m "$model" --ple "$TABLE" -f "$corpus" -c 512 -b 512 -ub 512 --chunks "$chunks" -ngl 99 -fa on > "$log" 2>&1
  local rc=$?
  echo "PPL_DONE $arm $name rc=$rc $(grep -a 'Final estimate' "$log" | tail -n1)"
  return $rc
}

run_aime32(){
  local arm=$1 model=${MODELS[$1]} port=1311 out=$OUT/$1/aime30-32k-xhigh.jsonl
  echo "AIME32 $arm start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$arm-aime32.log" $port \
    -m "$model" --ple "$TABLE" --lazy-mode auto -c 98304 -np 3 -ngl 99 -fa on -fit off --jinja || return 1
  "$PY" "$EVAL" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --family reasoning --limit 30 --max-tokens 32768 --concurrency 3 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --effort xhigh --thinking on \
    --out "$out" > "$LOGS/$arm-aime32.eval.log" 2>&1
  local rc=$?; stop_server
  echo "AIME32 $arm done rc=$rc $(tail -n1 "$LOGS/$arm-aime32.eval.log" | cut -c1-160)"
  return $rc
}

run_ifeval(){
  local arm=$1 model=${MODELS[$1]} port=1312
  echo "IFEval $arm start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$arm-ifeval.log" $port \
    -m "$model" --ple "$TABLE" --lazy-mode auto -c 16384 -np 2 -ngl 99 -fa on -t 8 \
    --spec-type none --jinja --reasoning off || return 1
  local log=$LOGS/$arm-ifeval.lm-eval.log
  PYTHONPATH= "$LMEVAL" run \
    --model local-chat-completions \
    --model_args "base_url=http://127.0.0.1:$port/v1/chat/completions,model=facet,tokenizer=$TOKENIZER,tokenizer_backend=huggingface,num_concurrent=2,max_retries=3,timeout=7200" \
    --tasks ifeval --apply_chat_template --batch_size 1 --include_path "$LMWRAP/tasks" \
    --gen_kwargs "max_gen_toks=1024,temperature=0,do_sample=false" \
    --output_path "$OUT/$arm/lm-eval-ifeval" --log_samples > "$log" 2>&1
  local rc=$?; stop_server
  echo "IFEval $arm done rc=$rc $(grep -a 'prompt_level_strict_acc' "$log" | tail -n1)"
  return $rc
}

run_tools(){
  local arm=$1 model=${MODELS[$1]} port=1313 out=$OUT/$1/tools100.jsonl
  echo "TOOLS $arm start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-$arm-tools.log" $port \
    -m "$model" --ple "$TABLE" --lazy-mode auto -c 32768 -np 1 -ngl 99 -fa on -fit off --jinja || return 1
  "$PY" "$EVAL" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --family tools --limit 100 --max-tokens 16384 --concurrency 1 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --effort high --thinking on \
    --out "$out" > "$LOGS/$arm-tools.eval.log" 2>&1
  local rc=$?; stop_server
  echo "TOOLS $arm done rc=$rc $(tail -n1 "$LOGS/$arm-tools.eval.log" | cut -c1-160)"
  return $rc
}

run_vision_quality(){
  local port=1314 out=$OUT/quality/vision150-f16.jsonl
  echo "VISION quality start $(date -u +%FT%TZ)"
  start_server "$LOGS/server-quality-vision150.log" $port \
    -m "${MODELS[quality]}" --ple "$TABLE" --mmproj "$MMPROJ" --image-min-tokens 1024 \
    -c 8192 -np 1 -ngl 99 -fa on -fit off -t 8 --jinja || return 1
  "$PY" "$VEVAL" --url "http://127.0.0.1:$port/v1/chat/completions" \
    --items "$VITEMS" --images "$IMAGES" --out "$out" --max-tokens 1024 --timeout 900 \
    > "$LOGS/quality-vision150.eval.log" 2>&1
  local rc=$?; stop_server
  echo "VISION quality done rc=$rc $(tail -n1 "$LOGS/quality-vision150.eval.log" | cut -c1-160)"
  return $rc
}

for arm in small quality; do
  run_ppl "$arm" wikitext2-test /home/penis/Desktop/work/facet-finish/eval/corpus/wikitext2-test.txt 200 || echo "FAIL PPL $arm wikitext2-test"
  run_ppl "$arm" c4-val "$SG/corpora/c4-val-0p6mb.txt" 50 || echo "FAIL PPL $arm c4"
  run_ppl "$arm" gsm8k-train "$SG/corpora/gsm8k-train-0p5mb.txt" 50 || echo "FAIL PPL $arm gsm8k"
  run_ppl "$arm" code-eval "$SG/corpora/code-eval-0p6mb.txt" 50 || echo "FAIL PPL $arm code"
done
run_vision_quality || echo "FAIL VISION quality"
echo "PASS1_ALL_DONE $(date -u +%FT%TZ)"
