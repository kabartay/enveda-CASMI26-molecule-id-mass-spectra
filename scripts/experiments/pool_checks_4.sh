#!/usr/bin/env bash
# Fourth batch, after pool_checks_3.sh and the external index: A9 (external MassBank) and A10 (in-batch network).
# A9 cannot show its real gain offline (every validation structure is in train); this checks class1 does not drop.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/pool-checks-4.log
py=.venv/bin/python
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
until grep -q "done" runs/pool-checks-3.log 2>/dev/null && [ -s data/cache/external_index/meta.json ]; do /bin/sleep 60; done
{
  echo "== $(date '+%F %T') A9 class1 + external MassBank"
  $py -m casmi evaluate $F --external --name c1-a9
  $py -m casmi compare runs/c1-cosine.json runs/c1-a9.json
  echo "== A10 class1 + network 0.35"
  $py -m casmi evaluate $F --network-lam 0.35 --name c1-a10
  $py -m casmi compare runs/c1-cosine.json runs/c1-a10.json
  echo "== A10 disjoint pool A3 + A4 + network 0.35"
  $py -m casmi evaluate $F --protocol disjoint --pool --analog-weight 1 --frag-weight 1 --network-lam 0.35 --name d-pool-a34-a10
  $py -m casmi compare runs/d-pool-a34.json runs/d-pool-a34-a10.json
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
