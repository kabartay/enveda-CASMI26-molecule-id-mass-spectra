#!/usr/bin/env bash
# Sixth batch (add-candidate-rescoring 3.1): every adopted option together, then A6 on the mixed set, then A10.
# Adopted: pool + A2 (pool window 7 ppm at +1.5 ppm), A3, A4, A8 (PubChemLite, popularity 0.1), A9 (external
# MassBank), A6, A10 (lam 0.35, after A6). Not adopted: A1, A5, A7. Library search keeps 10 ppm and no offset.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/pool-checks-6.log
py=.venv/bin/python
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
ALL="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --popularity-weight 0.1 --external"
{
  echo "== $(date '+%F %T') class1, all adopted options, with feature dump"
  $py -m casmi evaluate $F $ALL --name c1-all --dump-features runs/dump-c1-all.parquet
  $py -m casmi compare runs/c1-cosine.json runs/c1-all.json
  echo "== disjoint, all adopted options, with feature dump"
  $py -m casmi evaluate $F --protocol disjoint $ALL --name d-all --dump-features runs/dump-d-all.parquet
  $py -m casmi compare runs/d-pool-a34.json runs/d-all.json
  echo "== mixed set"
  $py scripts/experiments/merge_dumps.py mix-all \
    c1:runs/c1-all.json:runs/dump-c1-all.parquet d:runs/d-all.json:runs/dump-d-all.parquet
  echo "== A6 then A10 on the mixed set"
  $py scripts/experiments/ranker_then_network.py --dump runs/dump-mix-all.parquet --run runs/mix-all.json \
    --name mix-all-a6-a10
  $py -m casmi compare runs/mix-a6.json runs/mix-all-a6-a10-a6.json
  $py -m casmi compare runs/mix-all-a6-a10-a6.json runs/mix-all-a6-a10.json
  echo "== ranker on every fold, saved for predict"
  $py -m casmi train-ranker --dump runs/dump-mix-all.parquet --run runs/mix-all.json --save data/cache/ranker-all
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
