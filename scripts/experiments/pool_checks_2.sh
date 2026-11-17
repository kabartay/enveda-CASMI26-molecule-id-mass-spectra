#!/usr/bin/env bash
# Second batch, after pool_checks.sh: A7 leader-safe rank 1 on a mixed class1 + disjoint set.
# Waits for pool_checks.sh to log "done", then logs to runs/pool-checks-2.log.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/pool-checks-2.log
py=.venv/bin/python
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
until grep -q "done" runs/pool-checks.log 2>/dev/null; do /bin/sleep 60; done
{
  echo "== $(date '+%F %T') class1 with pool, A3 + A4, with feature dump"
  $py -m casmi evaluate $F --pool --analog-weight 1 --frag-weight 1 --name c1-pool-a34 \
    --dump-features runs/dump-c1-pool-a34.parquet
  echo "== mixed set: class1 + disjoint"
  $py scripts/experiments/merge_dumps.py mix-a34 \
    c1:runs/c1-pool-a34.json:runs/dump-c1-pool-a34.parquet d:runs/d-pool-a34.json:runs/dump-d-pool-a34.parquet
  echo "== A6 on the mixed set, and A7 leader-safe at 0.8 and 0.9"
  $py -m casmi train-ranker --dump runs/dump-mix-a34.parquet --run runs/mix-a34.json --name mix-a6 --leader-tau 0.8
  $py -m casmi compare runs/mix-a34.json runs/mix-a6.json
  $py -m casmi compare runs/mix-a6.json runs/mix-a6-leader.json
  $py -m casmi train-ranker --dump runs/dump-mix-a34.parquet --run runs/mix-a34.json --name mix-a6-t90 --leader-tau 0.9
  $py -m casmi compare runs/mix-a6.json runs/mix-a6-t90-leader.json
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
