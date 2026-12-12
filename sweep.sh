#!/usr/bin/env bash
# Budget sweep: intervention 1, 15 runs, no new code needed.
#
# The shortcut is "wander until you reach some object", and it is cheap only
# when there is time to wander. Shortening the episode prices it out. Measured
# chance falls 0.440 -> 0.200 -> 0.113 as the budget goes 64 -> 20 -> 10, so
# this is a continuous difficulty axis rather than a coarse level ladder.
#
# H3: as the budget tightens, does Language Reliance rise?
#
#   bash sweep.sh            # all 15 runs, sequentially
#   bash sweep.sh 20 14 10   # only these budgets
#
# ~10 min per run, so the full sweep is about 2.5 hours. Run it overnight, or
# split the budgets across two terminal tabs to halve that.
set -euo pipefail

BUDGETS=("${@:-40 30 20 14 10}")
# shellcheck disable=SC2206
BUDGETS=(${BUDGETS[@]})
SEEDS=(0 1 2)
STEPS=500000

echo "budgets: ${BUDGETS[*]}   seeds: ${SEEDS[*]}   steps: $STEPS"
echo "total runs: $(( ${#BUDGETS[@]} * ${#SEEDS[@]} ))"
echo

for b in "${BUDGETS[@]}"; do
  for s in "${SEEDS[@]}"; do
    name="b${b}"
    [ "$s" -ne 0 ] && name="b${b}_s${s}"
    if [ -f "runs/${name}/diagnostic.json" ]; then
      echo "== skip ${name} (already done)"
      continue
    fi
    echo "== ${name}  (budget ${b}, seed ${s})"
    python run_diagnostic.py --name "$name" --budget "$b" --seed "$s" \
        --steps "$STEPS" 2>&1 | grep -v "Sampling rejected" | tail -12
    echo
  done
done

echo "done. now:"
echo "  python aggregate.py --plot --sweep b"