#!/usr/bin/env bash
# Mixed self-trace + WikiText2-train + code imatrix, computed on the local 20 GB card.
# Uses the release-quality body (15.0 GB, fits GPU1) plus lazy PLE table; avoids the
# 66 GB F16 body auto-fit/streaming path that stalled with VRAM full.
set -uo pipefail
cd /home/penis/Desktop/work/facet-finish
export HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/opt/rocm/lib MOE_EXPERT_HEATMAP=0
BIN=/home/penis/Desktop/work/loom-scion-absorb/build-hip-release/bin/llama-imatrix
MODEL=models/Facet/Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf
TABLE=models/Facet/Facet-Qwen4-35B-A4B-table-PLE.gguf
OUT=calibration/imatrix-mixed.gguf
LOG=calibration/logs/imatrix-mixed.log
MON=calibration/logs/imatrix-mixed.vram.log
mkdir -p calibration/logs
rm -f "$OUT"
echo "MIXED_IMATRIX start $(date -u +%FT%TZ)" | tee "$LOG"
timeout 2400 "$BIN" -m "$MODEL" --ple "$TABLE" --lazy-mode auto \
  -f calibration/corpus-mixed.txt -c 512 -b 512 -ngl 99 -fa on --chunks 256 \
  -o "$OUT" >> "$LOG" 2>&1 &
PID=$!
: > "$MON"
killed=0
while kill -0 "$PID" 2>/dev/null; do
  used=$(amd-smi metric 2>/dev/null | awk '/GPU: 1/{f=1} f&&/USED_VISIBLE_VRAM/{print $2; exit}')
  act=$(amd-smi metric 2>/dev/null | awk '/GPU: 1/{f=1} f&&/GFX_ACTIVITY/{print $2; exit}')
  [ -z "${used:-}" ] && used=0
  echo "$(date -u +%FT%TZ) used_mib=$used gfx=${act:-0}" >> "$MON"
  if [ "$used" -gt 20100 ] 2>/dev/null; then
    echo "$(date -u +%FT%TZ) GUARD kill used_mib=$used" >> "$MON"
    kill "$PID" 2>/dev/null || true
    killed=1
    break
  fi
  sleep 5
done
wait "$PID" 2>/dev/null
rc=$?
max=$(awk -F'used_mib=' '{split($2,a," "); if(a[1]+0>m)m=a[1]+0} END{print m+0}' "$MON")
echo "MIXED_IMATRIX done rc=$rc killed=$killed max_gpu1_vram_mib=$max chunks=256 $(date -u +%FT%TZ) $(stat -c%s "$OUT" 2>/dev/null || echo 0)" | tee -a "$LOG"
exit "$rc"
