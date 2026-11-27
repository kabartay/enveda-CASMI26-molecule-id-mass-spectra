#!/usr/bin/env bash
# add-lb-calibration 3.3: re-decide A1 (entropy similarity) and spectrum_mean aggregation with the ranker retrained
# on their library features (a feature scale the shipped ranker never saw, as the tier taught). Same pool, A5 fold
# models, drops and ordinal ties as ranker-noprior-fp2 (fp_pipeline.sh); compares each against mix-fp2-noprior.
# Usage: scripts/experiments/search_recheck.sh NAME SEARCH_FLAGS...   e.g. entropy --similarity entropy
# Heavy: check memory_pressure first; one library pass peaks at about 4.8 GB.
set -uo pipefail
cd "$(dirname "$0")/../.."
name="$1"; shift
log=runs/search-recheck-$name.log
py=.venv/bin/python
fp=data/cache/fp_models/h2048s005-e300/e120
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
ALL="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --popularity-weight 0.1 --external"
NOPRIOR="--drop-feature score --drop-feature pool_popularity --drop-feature pool_n_entries
  --drop-feature pool_annotation_level --drop-feature pool_annotation_types --drop-feature pool_in_pubchemlite"
export VECLIB_MAXIMUM_THREADS=6 OMP_NUM_THREADS=6
{
  echo "== $(date '+%F %T') $name: class1 dump ($*)"
  nice -n 10 $py -m casmi evaluate $F $ALL "$@" --fp-models $fp --fp-weight 0 --name c1-$name \
    --dump-features runs/dump-c1-$name.parquet
  echo "== $(date '+%F %T') $name: disjoint dump"
  nice -n 10 $py -m casmi evaluate $F --protocol disjoint $ALL "$@" --fp-models $fp --fp-weight 0 --name d-$name \
    --dump-features runs/dump-d-$name.parquet
  $py scripts/experiments/merge_dumps.py mix-$name c1:runs/c1-$name.json:runs/dump-c1-$name.parquet \
    d:runs/d-$name.json:runs/dump-d-$name.parquet
  $py -m casmi train-ranker --dump runs/dump-mix-$name.parquet --run runs/mix-$name.json --name mix-$name-noprior \
    $NOPRIOR --rank-ties ordinal --save data/cache/ranker-$name
  $py -m casmi compare runs/mix-fp2-noprior.json runs/mix-$name-noprior.json
  echo "== $(date '+%F %T') $name: done"
} >> "$log" 2>&1
