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
A held-out set SHALL group the reference spectra of the chosen folds into one query per structure, with the structure's SMILES as the answer, keeping only spectra that look like test spectra (one of the ten test adducts, raw base peak at least 1,000 counts when known, |precursor error| at most 20 ppm). Which references stay searchable is set by the evaluation protocol.

#### Scenario: Fold 0 of enveda-np-examples
- **WHEN** `python -m casmi holdout-stats --fold 0 --library enveda-np-examples` runs
- **THEN** it reports the number of held-out structures and spectra (50 and 243 on 2026-11-16, metric-key folds)

### Requirement: Evaluation protocols
`python -m casmi evaluate` SHALL support two protocols. `class1` hides only the query libraries' spectra of the held-out fold, so other libraries' spectra of the same structures stay searchable, as for a class-1 test molecule measured anew. `disjoint` hides every spectrum of the fold's structures, as for class 2 and 3. Results SHALL be reported separately for queries whose structure keeps library spectra and for those that keep none.

#### Scenario: Class-1 protocol keeps other libraries
- **WHEN** fold F is held out from `enveda-np-examples` under `class1`
- **THEN** that library's spectra of fold-F structures are hidden and their `gnps` (or any other library's) spectra remain searchable

#### Scenario: Disjoint protocol
- **WHEN** fold F is held out under `disjoint`
- **THEN** no spectrum of a fold-F structure is searchable, and library search can only score through other structures

### Requirement: Disjoint protocol with an external pool
Under the `disjoint` protocol the evaluation SHALL hide the held-out fold's structures from the training library and from the training part of the candidate pool, and SHALL keep external-pool structures, as for a class-2 test molecule.

#### Scenario: Held-out structure also in COCONUT
- **WHEN** a held-out structure is in COCONUT
- **THEN** it can still be proposed by the pool generator, but never by library search
