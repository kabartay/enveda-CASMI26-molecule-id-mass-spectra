# validation Specification

## Purpose
Defines how validation sets are built so that no structure seen as a reference is also scored as a query.

## Requirements

### Requirement: Structure-disjoint folds
Every structure SHALL belong to exactly one of 5 folds, chosen by a stable salted hash of its metric identity key (the tautomer-canonical InChIKey14 of the scoring capability, not the shipped `inchikey14` column), so all of its spectra from every library, and every tautomer the metric treats as the same answer, fall in the same fold.

#### Scenario: Stable assignment
- **WHEN** the same key is hashed twice, in any process
- **THEN** it gets the same fold, and 5,000 random keys put more than 900 in each fold

#### Scenario: Tautomers with different shipped keys
- **WHEN** two training structures have different shipped `inchikey14` but the same metric key
- **THEN** they are in the same fold

### Requirement: Held-out queries
A held-out set SHALL group the reference spectra of the chosen folds into one query per structure, with the structure's SMILES as the answer, and the references used for searching SHALL exclude those folds.

#### Scenario: Fold 0 of enveda-np-examples
- **WHEN** `python -m casmi holdout-stats --fold 0 --library enveda-np-examples` runs
- **THEN** it reports the number of held-out structures and spectra (50 and 245 on 2026-11-16)
