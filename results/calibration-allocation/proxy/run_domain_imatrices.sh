#!/usr/bin/env bash
# Compute two disjoint calibration-domain imatrices for stability check.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
BIN=/home/penis/Desktop/work/loom-scion-absorb/build-hip-release/bin/llama-imatrix
MODEL=models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
TABLE=models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
mkdir -p calibration/proxy/logs
run_one(){
  local name=$1 corpus=$2 chunks=$3
  local out="calibration/proxy/imatrix-${name}.gguf"
  local log="calibration/proxy/logs/imatrix-${name}.log"
  echo "DOMAIN_IMATRIX $name start $(date -u +%FT%TZ) chunks=$chunks" | tee -a "$log"
  rm -f "$out"
  timeout 1200 "$BIN" -m "$MODEL" --ple "$TABLE" --lazy-mode auto \
    -f "$corpus" -c 512 -b 512 -ngl 99 -fa on --chunks "$chunks" -o "$out" >> "$log" 2>&1
  echo "DOMAIN_IMATRIX $name done rc=$? $(date -u +%FT%TZ) size=$(stat -c%s "$out" 2>/dev/null || echo 0)" | tee -a "$log"
}
run_one reasoning calibration/proxy/corpus-reasoning.txt 175
run_one codeinst calibration/proxy/corpus-codeinst.txt 190
echo "DOMAIN_IMATRICES_DONE $(date -u +%FT%TZ)"
