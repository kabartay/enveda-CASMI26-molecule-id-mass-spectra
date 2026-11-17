#!/usr/bin/env bash
# LB ablation B (add-lb-calibration): the adopted pipeline's dumps plus the A5 fp_ll feature (weight 0: feature
# only, the score is unchanged), A6 retrained on them, saved for a Kaggle run.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/lb-ablation-fp.log
py=.venv/bin/python
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
ALL="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --popularity-weight 0.1 --external"
FP="--fp-models data/cache/fp_models/fp_models --fp-weight 0"
{
  echo "== $(date '+%F %T') class1 + fp_ll"
  $py -m casmi evaluate $F $ALL $FP --name c1-all-fp --dump-features runs/dump-c1-all-fp.parquet
  echo "== disjoint + fp_ll"
  $py -m casmi evaluate $F --protocol disjoint $ALL $FP --name d-all-fp --dump-features runs/dump-d-all-fp.parquet
  $py scripts/experiments/merge_dumps.py mix-all-fp \
    c1:runs/c1-all-fp.json:runs/dump-c1-all-fp.parquet d:runs/d-all-fp.json:runs/dump-d-all-fp.parquet
  $py -m casmi train-ranker --dump runs/dump-mix-all-fp.parquet --run runs/mix-all-fp.json --name mix-all-fp-a6 \
    --save data/cache/ranker-fp
  $py -m casmi compare runs/mix-all-a6-a10-a6.json runs/mix-all-fp-a6.json
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
