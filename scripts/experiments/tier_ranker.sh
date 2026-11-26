#!/usr/bin/env bash
# add-pubchem-tier: retrain the ranker on candidate lists that include PubChem tier candidates.
# Same pool settings, A5 fold models, dropped features and ordinal ties as ranker-noprior-fp2 (fp_pipeline.sh), plus
# --tier; class1 and disjoint dumps on np-examples (5 folds), merged as before. Compares against mix-fp2-noprior.
# Writes data/cache/ranker-tier100. Heavy: check memory_pressure first; one library pass peaks at about 4.8 GB.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/tier-ranker.log
py=.venv/bin/python
fp=data/cache/fp_models/h2048s005-e300/e120
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
ALL="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --popularity-weight 0.1 --external"
TIER="--tier data/external/pubchem-tier --tier-top-n 100"
NOPRIOR="--drop-feature score --drop-feature pool_popularity --drop-feature pool_n_entries
  --drop-feature pool_annotation_level --drop-feature pool_annotation_types --drop-feature pool_in_pubchemlite"
export VECLIB_MAXIMUM_THREADS=6 OMP_NUM_THREADS=6
{
  echo "== $(date '+%F %T') class1 dump with the tier"
  nice -n 10 $py -m casmi evaluate $F $ALL $TIER --fp-models $fp --fp-weight 0 --name c1-tier \
    --dump-features runs/dump-c1-tier.parquet
  echo "== $(date '+%F %T') disjoint dump with the tier"
  nice -n 10 $py -m casmi evaluate $F --protocol disjoint $ALL $TIER --fp-models $fp --fp-weight 0 --name d-tier \
    --dump-features runs/dump-d-tier.parquet
  $py scripts/experiments/merge_dumps.py mix-tier c1:runs/c1-tier.json:runs/dump-c1-tier.parquet \
    d:runs/d-tier.json:runs/dump-d-tier.parquet
  $py -m casmi train-ranker --dump runs/dump-mix-tier.parquet --run runs/mix-tier.json --name mix-tier-noprior $NOPRIOR \
    --rank-ties ordinal --save data/cache/ranker-tier100
  $py -m casmi compare runs/mix-fp2-noprior.json runs/mix-tier-noprior.json
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
