#!/usr/bin/env bash
# add-fp-tier 3.1: ranker trained with fingerprint-selected PubChem tier candidates at ranking depth 300.
# Three protocols on np-examples (5 folds): class1, disjoint, and outside (the fold's answers removed from the pool,
# so only the tier can propose them, as for a test molecule outside our pool). Same pool settings, A5 fold models
# and ordinal ties as ranker-noprior-fp2; the documentation features (tier_popularity, tier_doc_rank, tier_np_bits)
# are dropped with the other fame features, since np-examples answers are studied compounds.
# Compares on the shared molecules: c1+d against mix-fp2-noprior, c1 alone (must not lose), and reports outside.
# Writes data/cache/ranker-fptier. Heavy: check memory_pressure first (one pass peaks at about 7.4 GB).
set -uo pipefail
cd "$(dirname "$0")/../.."
log=runs/fp-tier-ranker.log
py=.venv/bin/python
fp=data/cache/fp_models/h2048s005-e300/e120
F="--fold 0 --fold 1 --fold 2 --fold 3 --fold 4"
ALL="--pool --pool-ppm 7 --pool-offset 1.5 --analog-weight 1 --frag-weight 1 --pubchemlite --popularity-weight 0.1 --external"
TIER="--tier data/external/pubchem-tier --tier-top-n 100 --tier-fp-top-n 100 --rank-depth 300"
DROP="--drop-feature score --drop-feature pool_popularity --drop-feature pool_n_entries
  --drop-feature pool_annotation_level --drop-feature pool_annotation_types --drop-feature pool_in_pubchemlite
  --drop-feature tier_popularity --drop-feature tier_doc_rank --drop-feature tier_np_bits"
export VECLIB_MAXIMUM_THREADS=6 OMP_NUM_THREADS=6
{
  for proto in class1 disjoint outside; do
    echo "== $(date '+%F %T') $proto dump"
    nice -n 10 $py -m casmi evaluate $F --protocol $proto $ALL $TIER --fp-models $fp --fp-weight 0 \
      --name fpt-$proto --dump-features runs/dump-fpt-$proto.parquet
  done
  $py scripts/experiments/merge_dumps.py mix-fpt c1:runs/fpt-class1.json:runs/dump-fpt-class1.parquet \
    d:runs/fpt-disjoint.json:runs/dump-fpt-disjoint.parquet o:runs/fpt-outside.json:runs/dump-fpt-outside.parquet
  $py -m casmi train-ranker --dump runs/dump-mix-fpt.parquet --run runs/mix-fpt.json --name mix-fpt-ranked $DROP \
    --rank-ties ordinal --save data/cache/ranker-fptier
  $py scripts/experiments/subset_run.py runs/mix-fpt-ranked.json runs/mix-fpt-ranked-c1d.json c1: d:
  $py scripts/experiments/subset_run.py runs/mix-fpt-ranked.json runs/mix-fpt-ranked-c1.json c1:
  $py scripts/experiments/subset_run.py runs/mix-fpt-ranked.json runs/mix-fpt-ranked-o.json o:
  $py scripts/experiments/subset_run.py runs/mix-fp2-noprior.json runs/mix-fp2-noprior-c1.json c1:
  echo "-- c1 + disjoint against mix-fp2-noprior"
  $py -m casmi compare runs/mix-fp2-noprior.json runs/mix-fpt-ranked-c1d.json
  echo "-- class1 alone"
  $py -m casmi compare runs/mix-fp2-noprior-c1.json runs/mix-fpt-ranked-c1.json
  echo "== $(date '+%F %T') done"
} >> "$log" 2>&1
