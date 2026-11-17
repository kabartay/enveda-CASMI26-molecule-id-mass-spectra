#!/usr/bin/env bash
# Third batch, after pool_checks_2.sh: A8 PubChemLite candidates, then its popularity prior (disjoint, np-examples).
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/pool-checks-3.log
py=.venv/bin/python
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
until grep -q "done" runs/pool-checks-2.log 2>/dev/null; do /bin/sleep 60; done
{
  echo "== $(date '+%F %T') A8a PubChemLite candidates (no popularity)"
  $py -m casmi evaluate $F --protocol disjoint --pool --pubchemlite --name d-pool-a8a
  $py -m casmi compare runs/d-pool.json runs/d-pool-a8a.json
  for w in 0.1 0.3; do
    echo "== A8b popularity weight $w"
    $py -m casmi evaluate $F --protocol disjoint --pool --pubchemlite --popularity-weight $w --name d-pool-a8b-$w
    $py -m casmi compare runs/d-pool-a8a.json runs/d-pool-a8b-$w.json
  done
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
