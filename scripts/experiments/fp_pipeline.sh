#!/usr/bin/env bash
# improve-fingerprint-model 3.1: v5's pipeline with only the A5 model replaced (2048 wide, synthetic rate 0.05,
# 120 epochs). Same pool settings, same dropped features and ordinal ties as ranker-noprior-fp, so the LB compares
# fingerprint models only. Also trains the `full` model the notebook needs.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/fp-pipeline.log
py=.venv/bin/python
fp=data/cache/fp_models/h2048s005-e300/e120
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
ALL="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --popularity-weight 0.1 --external"
NOPRIOR="--drop-feature score --drop-feature pool_popularity --drop-feature pool_n_entries
  --drop-feature pool_annotation_level --drop-feature pool_annotation_types --drop-feature pool_in_pubchemlite"
export VECLIB_MAXIMUM_THREADS=6 OMP_NUM_THREADS=6
{
  echo "== $(date '+%F %T') full model, 120 epochs"
  nice -n 10 $py -m casmi train-fingerprint --out $fp --models full --epochs 120 --hidden 2048 2048 --synthetic-rate 0.05 &
  train=$!
  echo "== $(date '+%F %T') class1 dump with the new fold models"
  nice -n 10 $py -m casmi evaluate $F $ALL --fp-models $fp --fp-weight 0 --name c1-fp2 --dump-features runs/dump-c1-fp2.parquet
  $py scripts/experiments/merge_dumps.py mix-fp2 c1:runs/c1-fp2.json:runs/dump-c1-fp2.parquet \
    d:runs/d-fp-h2048s005-e300-e120.json:runs/dump-d-fp-h2048s005-e300-e120.parquet
  $py -m casmi train-ranker --dump runs/dump-mix-fp2.parquet --run runs/mix-fp2.json --name mix-fp2-noprior $NOPRIOR \
    --rank-ties ordinal --save data/cache/ranker-noprior-fp2
  $py -m casmi compare runs/mix-all-noprior-fp.json runs/mix-fp2-noprior.json
  wait $train
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
