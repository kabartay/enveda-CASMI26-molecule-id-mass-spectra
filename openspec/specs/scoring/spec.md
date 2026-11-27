# scoring Specification

## Purpose
Defines the local replica of the competition metric and the rule that decides whether a change is adopted.

## Requirements

### Requirement: Official identity key
A structure's key SHALL be computed as the official metric does: parse with RDKit 2026.03.3, remove stereochemistry, canonicalise the tautomer with `TautomerEnumerator`, take the first 14 characters of the InChIKey. A SMILES that does not parse SHALL have no key and never match.

#### Scenario: Stereo-pinned tautomer
- **WHEN** `C=C(C)C1CCC2CCC(=O)C=C2C1` and `C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1` are keyed
- **THEN** both keys are equal

#### Scenario: Glucose
- **WHEN** a stereo and a stereo-free glucose SMILES are keyed
- **THEN** both give `WQZGKKKJIJFFOK`

### Requirement: Reciprocal rank
Each molecule SHALL score 1/rank of its first guess whose key is among the accepted keys (answers may list several, comma-separated), or 0; guesses after position 25 and molecules without predictions score 0. MRR is the mean over all answer molecules.

#### Scenario: Metric notebook example
- **WHEN** answers are `CCO` and `c1ccccc1` and guesses are `CCO;CC(=O)O` and `CC(=O)O;c1ccccc1`
- **THEN** MRR is 0.75

### Requirement: Adoption rule
A change SHALL be adopted only when the paired bootstrap (2,000 resamples over molecules) 95% interval of its MRR gain over the current pipeline is above zero AND the mean gain is positive in every fold.

#### Scenario: One fold worse
- **WHEN** the overall interval is above zero but one fold's mean gain is negative
- **THEN** the change is not adopted and the per-fold gains are recorded

### Requirement: Fingerprint-only ranking measure
The project SHALL measure a fingerprint model by the reciprocal rank of the answer among a dump's pool candidates ordered by the model's score alone, so that the measure does not depend on any prior feature.

#### Scenario: Disjoint dump
- **WHEN** `fp_only_mrr.py` runs on a dump whose pool candidates carry `fp_ll`
- **THEN** it reports the MRR over the disjoint molecules and per fold, ranking ties at their best rank and counting an answer outside the first 25 as 0
