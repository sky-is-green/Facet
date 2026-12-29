#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/penis/Desktop/work/facet-capability
PY=/home/penis/Desktop/work/.envs/scion-rocm/bin/python
cd "$ROOT"
mkdir -p strata-D3/results/ppl strata-D3/logs
for spec in "wikitext2-test 200" "c4-val 50" "gsm8k-train 50" "code-eval 50"; do
  set -- $spec; name=$1; chunks=$2
  echo "PPL_START $name $(date -Is)"
  $PY scripts/strata_ppl_logpos.py --ids "strata-D3/prep/corpus-ids/${name}-ids.npy" \
    --chunks "$chunks" --tag "D3-strata-${name}" --out strata-D3/results/ppl \
    > "strata-D3/logs/ppl-${name}.out" 2>&1
  echo "PPL_DONE $name rc=$? $(tail -1 strata-D3/logs/ppl-${name}.out)"
done
echo PPL_ALL_DONE $(date -Is)
