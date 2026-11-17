#!/usr/bin/env bash
# Checks of the adopted ideas A2-A4 and A6 on the COCONUT + training pool (add-coconut-retrieval 1.2, 3.1-3.3).
# Waits for data/cache/coconut.parquet, then runs every evaluation in sequence and logs to runs/pool-checks.log.
# Queries: enveda-np-examples, 5 folds. disjoint = class-2 situation (held-out structures keep only COCONUT).
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/pool-checks.log
py=.venv/bin/python
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
until [ -s data/cache/coconut.parquet ]; do /bin/sleep 60; done
{
  echo "== $(date '+%F %T') cache ready"; cat runs/coconut-cache-2026-11-17.log
  echo "== 1.2 recall ceiling on metric keys"; $py scripts/experiments/candidate_recall_ceiling.py --metric-keys
  echo "== 3.1 disjoint, pool prior only (baseline)"; $py -m casmi evaluate $F --protocol disjoint --pool --name d-pool
  echo "== A2 offset +1.5 ppm, 7 ppm"; $py -m casmi evaluate $F --protocol disjoint --pool --mass-offset 1.5 --ppm 7 --name d-pool-a2
  $py -m casmi compare runs/d-pool.json runs/d-pool-a2.json
  echo "== A3 analogue propagation"; $py -m casmi evaluate $F --protocol disjoint --pool --analog-weight 1 --name d-pool-a3
  $py -m casmi compare runs/d-pool.json runs/d-pool-a3.json
  echo "== A4 fragment explanation"; $py -m casmi evaluate $F --protocol disjoint --pool --frag-weight 1 --name d-pool-a4
  $py -m casmi compare runs/d-pool.json runs/d-pool-a4.json
  echo "== A3 + A4, with feature dump"
  $py -m casmi evaluate $F --protocol disjoint --pool --analog-weight 1 --frag-weight 1 --name d-pool-a34 \
    --dump-features runs/dump-d-pool-a34.parquet
  $py -m casmi compare runs/d-pool.json runs/d-pool-a34.json
  echo "== A6 learned ranker (leave-one-fold-out on the A3 + A4 dump)"
  $py -m casmi train-ranker --dump runs/dump-d-pool-a34.parquet --run runs/d-pool-a34.json --name d-pool-a6
  $py -m casmi compare runs/d-pool-a34.json runs/d-pool-a6.json
  $py -m casmi compare runs/d-pool.json runs/d-pool-a6.json
  echo "== 3.3 class1 with the pool must not drop"; $py -m casmi evaluate $F --pool --name c1-pool
  $py -m casmi compare runs/c1-cosine.json runs/c1-pool.json
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
