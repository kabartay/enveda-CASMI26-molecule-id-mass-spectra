## Why

Library search alone scores 0.142 on the public board against 0.48-0.49 for public notebooks: most test
molecules have no spectra in the training data, so their answer is never a candidate. COCONUT (CC0,
November 2026, 479,689 distinct structures) holds 94% of the `enveda-np-examples` structures and 73-77%
of the RIKEN, MoNA and MS-DIAL structures (`scripts/experiments/candidate_recall_ceiling.py`), so it can
put the answer into the list for most natural products. Public versions of the same idea scored 0.163
(library + COCONUT fallback) before any learned ranking.

## What Changes

- COCONUT cache: metric key (RDKit 2026.3.3, same keyer as training), formula, neutral mass, NP-likeness
  and curation level of every COCONUT row, deduplicated on the metric key; built once by
  `build-coconut-cache` from the downloaded CSV.
- Candidate pool = COCONUT + training structures, one entry per metric key, mass-sorted.
- `PoolRetrievalGenerator` (implements `CandidateGenerator`): pool structures within the ppm window of
  the neutral mass implied by each query spectrum's precursor and adduct, scored by a prior.
- Priors (first version, no spectra used): measured in any training library, NP-likeness, COCONUT
  curation level, mass error. Weights fixed by hand first, then compared under the adoption rule.
- Merge: library-search candidates above the cosine floor first, then retrieval candidates; one slot per
  metric key.
- Validation: the `disjoint` protocol also hides the held-out fold's structures from the pool's
  training part (COCONUT keeps them, as for a real class-2 molecule).

## Non-goals

No spectrum-based ranking of retrieved candidates (fingerprint model, fragment scoring, forward models):
that is the next change. No PubChem yet. No public-notebook code or assets.

## Falsified by

Retrieval is dropped if, on np-examples structures held out with the `disjoint` protocol, the merged
pipeline's MRR does not beat library search alone (0 by construction) by more than a random order of the
window (about 0.07), or if it lowers the `class1` MRR (0.900) under the adoption rule.

## Cost

ESTIMATED: keying 739k COCONUT SMILES about 30 min with 6 workers at normal machine load (training:
277k in 660 s); cache under 100 MB; retrieval under 0.1 s per molecule. The cache is not derived from
competition data, so it may go to Kaggle as a private dataset (owner approves the upload).

## Capabilities

### Modified Capabilities
- `candidate-generation`: retrieval from an external structure pool; merging generators.
- `validation`: the `disjoint` protocol with an external pool.

## Impact

New `casmi/adapters/coconut.py` and `casmi/adapters/pool_retrieval.py`; CLI `build-coconut-cache`,
`evaluate --generators`; the Kaggle notebook attaches the COCONUT cache.
