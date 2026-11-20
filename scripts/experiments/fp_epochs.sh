#!/usr/bin/env bash
# improve-fingerprint-model 2.1: fold-specific A5 models trained 60 epochs with checkpoints at 20 and 40, then the
# disjoint dump scored by each, measured by the fingerprint-only MRR (no prior can lift it).
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/fp-epochs.log
py=.venv/bin/python
out=data/cache/fp_models/e60
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
ALL="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --popularity-weight 0.1 --external"
export VECLIB_MAXIMUM_THREADS=6 OMP_NUM_THREADS=6
{
  echo "== $(date '+%F %T') train 60 epochs"
  nice -n 10 $py -m casmi train-fingerprint --out $out --models 0 1 2 3 4 --epochs 60 --checkpoint 20 --checkpoint 40
  for m in e20 e40 e60; do
    dir=$out/$m; [ "$m" = e60 ] && dir=$out
    echo "== $(date '+%F %T') disjoint dump with $m"
    nice -n 10 $py -m casmi evaluate $F --protocol disjoint $ALL --fp-models $dir --fp-weight 0 --name d-fp-$m \
      --dump-features runs/dump-d-fp-$m.parquet
    $py scripts/experiments/fp_only_mrr.py runs/dump-d-fp-$m.parquet --prefix ""
  done
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
