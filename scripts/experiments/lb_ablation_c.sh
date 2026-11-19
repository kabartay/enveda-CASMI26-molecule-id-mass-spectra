#!/usr/bin/env bash
# LB ablation C (add-lb-calibration): rank features with shared ties (no score-order back door), the ranker also
# without the studied-compound marks (in COCONUT, NP-likeness), and the pool's prior reduced to "has training
# spectra" and mass error, so fame no longer decides which candidates reach the ranker.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/lb-ablation-c.log
py=.venv/bin/python
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
BASE="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --external"
P0="--popularity-weight 0 --prior np_likeness=0 --prior annotation=0 --prior entries=0"
NOPRIOR="--drop-feature score --drop-feature pool_popularity --drop-feature pool_n_entries
  --drop-feature pool_annotation_level --drop-feature pool_annotation_types --drop-feature pool_in_pubchemlite"
STUDIED="--drop-feature pool_in_coconut --drop-feature pool_np_likeness"
{
  echo "== $(date '+%F %T') tie fix on the v4 dump"
  $py -m casmi train-ranker --dump runs/dump-mix-all.parquet --run runs/mix-all.json --name mix-all-noprior-min $NOPRIOR
  $py -m casmi compare runs/mix-all-noprior.json runs/mix-all-noprior-min.json
  $py -m casmi train-ranker --dump runs/dump-mix-all.parquet --run runs/mix-all.json --name mix-all-noprior2-min \
    $NOPRIOR $STUDIED
  echo "== $(date '+%F %T') class1, pool prior without fame"
  $py -m casmi evaluate $F $BASE $P0 --name c1-p0 --dump-features runs/dump-c1-p0.parquet
  echo "== $(date '+%F %T') disjoint, pool prior without fame"
  $py -m casmi evaluate $F --protocol disjoint $BASE $P0 --name d-p0 --dump-features runs/dump-d-p0.parquet
  $py scripts/experiments/merge_dumps.py mix-p0 c1:runs/c1-p0.json:runs/dump-c1-p0.parquet d:runs/d-p0.json:runs/dump-d-p0.parquet
  $py -m casmi train-ranker --dump runs/dump-mix-p0.parquet --run runs/mix-p0.json --name mix-p0-c \
    $NOPRIOR $STUDIED --save data/cache/ranker-c
  $py -m casmi compare runs/mix-all-noprior2-min.json runs/mix-p0-c.json
  echo "== $(date '+%F %T') same with 300 pool candidates (without fame, the prior's top 100 lost 48 of 250 answers)"
  $py -m casmi evaluate $F $BASE $P0 --pool-max 300 --name c1-p0-300 --dump-features runs/dump-c1-p0-300.parquet
  $py -m casmi evaluate $F --protocol disjoint $BASE $P0 --pool-max 300 --name d-p0-300 \
    --dump-features runs/dump-d-p0-300.parquet
  $py scripts/experiments/merge_dumps.py mix-p0-300 c1:runs/c1-p0-300.json:runs/dump-c1-p0-300.parquet \
    d:runs/d-p0-300.json:runs/dump-d-p0-300.parquet
  $py -m casmi train-ranker --dump runs/dump-mix-p0-300.parquet --run runs/mix-p0-300.json --name mix-p0-300-c \
    $NOPRIOR $STUDIED --save data/cache/ranker-c300
  $py -m casmi compare runs/mix-p0-c.json runs/mix-p0-300-c.json
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
