## ADDED Requirements

### Requirement: Fingerprint-only ranking measure
The project SHALL measure a fingerprint model by the reciprocal rank of the answer among a dump's pool candidates ordered by the model's score alone, so that the measure does not depend on any prior feature.

#### Scenario: Disjoint dump
- **WHEN** `fp_only_mrr.py` runs on a dump whose pool candidates carry `fp_ll`
- **THEN** it reports the MRR over the disjoint molecules and per fold, ranking ties at their best rank and counting an answer outside the first 25 as 0
