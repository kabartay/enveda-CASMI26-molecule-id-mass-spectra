#!/usr/bin/env bash
# improve-fingerprint-model 2.x: fold-specific A5 models trained 60 epochs (checkpoints at 20 and 40) with extra
# train-fingerprint options, then the disjoint dump scored by each checkpoint and measured by the fingerprint-only MRR.
# Usage: scripts/experiments/fp_sweep.sh NAME [train-fingerprint options...]   e.g. fp_sweep.sh h2048 --hidden 2048 2048
set -uo pipefail
cd "$(dirname "$0")/../.."
name=$1; shift
log=runs/fp-$name.log
py=.venv/bin/python
out=data/cache/fp_models/$name
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
ALL="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --popularity-weight 0.1 --external"
export VECLIB_MAXIMUM_THREADS=6 OMP_NUM_THREADS=6
{
  echo "== $(date '+%F %T') train $name: $*"
  nice -n 10 $py -m casmi train-fingerprint --out "$out" --models 0 1 2 3 4 --epochs 60 --checkpoint 20 --checkpoint 40 "$@"
  for m in e20 e40 e60; do
    dir=$out/$m; [ "$m" = e60 ] && dir=$out
    echo "== $(date '+%F %T') disjoint dump with $name $m"
    nice -n 10 $py -m casmi evaluate $F --protocol disjoint $ALL --fp-models "$dir" --fp-weight 0 --name "d-fp-$name-$m" \
      --dump-features "runs/dump-d-fp-$name-$m.parquet"
    $py scripts/experiments/fp_only_mrr.py "runs/dump-d-fp-$name-$m.parquet" --prefix ""
  done
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
