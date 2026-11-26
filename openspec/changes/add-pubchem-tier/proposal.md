## Why

Our candidates come from the training library, COCONUT and PubChemLite (about 470k structures). Public pipelines draw
class-2 candidates from a 105,875,489-structure PubChem tier ranked by documentation, and removing those candidates
cost their LB 0.464 -> 0.409 (author-measured). On 250 held-out np-examples the tier holds the answer in its 7 ppm
window for 96.8%, and in its 100 best-documented rows for 84.0% (MEASURED 2026-11-25; np-examples flatter
documentation).

## What Changes

- `casmi.adapters.pubchem_tier`: the tier's plain NumPy arrays memory-mapped with `allow_pickle=False` (mass, SMILES
  buffer, documentation, NP bits, standard InChIKey first block); `TierGenerator` proposes the best-documented rows of
  the query's mass windows as pool-like candidates, minus keys the pool already proposes; `TierAnnotator` gives every
  candidate the tier's documentation (`tier_popularity`) for priors after the ranker.
- `predict` / `evaluate --tier DIR --tier-top-n N`; the submission notebook's `TIER_TOP_N` attaches the public dataset
  `dmitriigluzdov/casmi26-pubchem-popularity-prior` (licence "other": source licences, non-commercial with
  attribution; used as input data, never redistributed).

## Non-goals

The dataset's 69 GB of precomputed fingerprints (our fingerprint model has its own bits); retraining the ranker on
tier candidates (a later change if the LB moves); the virtual natural-product tier.

## Falsified by

If the tier arm does not beat its non-tier twin on the public LB by more than 0.004, documentation-ranked PubChem
candidates do not reach our lists' top ranks through the current ranker, and the ranker must be retrained on dumps
with tier candidates before the tier can help.

## Cost

About 10 GB of arrays locally; 0.8 s per molecule to generate (about 5 min on the hidden test); one submission per arm.
