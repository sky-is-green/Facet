#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/penis/Desktop/work/facet-capability
W=$ROOT/strata-small-d1
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
cd "$ROOT"
mkdir -p "$W/results/ppl" "$W/logs"
for spec in "wikitext2-test 200" "c4-val 50" "gsm8k-train 50" "code-eval 50"; do
  set -- $spec; name=$1; chunks=$2
  echo "PPL_START $name $(date -Is)"
  $PY "$ROOT/scripts/strata_ppl_logpos.py" \
    --config "$W/config-small-d1-ppl-score.json" \
    --ids "$W/prep/corpus-ids/${name}-ids.npy" \
    --chunks "$chunks" --tag "small-d1-strata-${name}" \
    --out "$W/results/ppl" > "$W/logs/ppl-${name}.out" 2>&1
  rc=$?
  echo "PPL_DONE $name rc=$rc $(tail -1 "$W/logs/ppl-${name}.out")"
  [ $rc -eq 0 ] || exit $rc
done
echo "PPL_ALL_DONE $(date -Is)"
