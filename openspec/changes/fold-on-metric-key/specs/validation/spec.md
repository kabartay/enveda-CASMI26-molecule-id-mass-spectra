## MODIFIED Requirements

### Requirement: Structure-disjoint folds
Every structure SHALL belong to exactly one of 5 folds, chosen by a stable salted hash of its metric identity key (the tautomer-canonical InChIKey14 of the scoring capability, not the shipped `inchikey14` column), so all of its spectra from every library, and every tautomer the metric treats as the same answer, fall in the same fold.

#### Scenario: Stable assignment
- **WHEN** the same key is hashed twice, in any process
- **THEN** it gets the same fold, and 5,000 random keys put more than 900 in each fold

#### Scenario: Tautomers with different shipped keys
- **WHEN** two training structures have different shipped `inchikey14` but the same metric key
- **THEN** they are in the same fold
