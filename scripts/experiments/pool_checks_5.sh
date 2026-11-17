#!/usr/bin/env bash
# Fifth batch: A5 fingerprint model, after pool_checks_4.sh and the Kaggle training run (fold models present).
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/pool-checks-5.log
py=.venv/bin/python
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
until grep -q "done" runs/pool-checks-4.log 2>/dev/null && [ -n "$(find data/cache/fp_models -name fold4.npz 2>/dev/null)" ]; do
  /bin/sleep 60
done
models=$(dirname "$(find data/cache/fp_models -name fold4.npz | head -1)")
{
  echo "== $(date '+%F %T') A5 fingerprint model ($models), disjoint pool"
  $py -m casmi evaluate $F --protocol disjoint --pool --fp-models "$models" --fp-weight 1 --name d-pool-a5
  $py -m casmi compare runs/d-pool.json runs/d-pool-a5.json
  echo "== A5 + A3 + A4"
  $py -m casmi evaluate $F --protocol disjoint --pool --analog-weight 1 --frag-weight 1 --fp-models "$models" \
    --fp-weight 1 --name d-pool-a345 --dump-features runs/dump-d-pool-a345.parquet
  $py -m casmi compare runs/d-pool-a34.json runs/d-pool-a345.json
  echo "== A6 on the A3 + A4 + A5 dump"
  $py -m casmi train-ranker --dump runs/dump-d-pool-a345.parquet --run runs/d-pool-a345.json --name d-pool-a345-a6
  $py -m casmi compare runs/d-pool-a345.json runs/d-pool-a345-a6.json
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
