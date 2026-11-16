## MODIFIED Requirements

### Requirement: Held-out queries
A held-out set SHALL group the reference spectra of the chosen folds into one query per structure, with the structure's SMILES as the answer, keeping only spectra that look like test spectra (one of the ten test adducts, raw base peak at least 1,000 counts when known, |precursor error| at most 20 ppm). Which references stay searchable is set by the evaluation protocol.

#### Scenario: Fold 0 of enveda-np-examples
- **WHEN** `python -m casmi holdout-stats --fold 0 --library enveda-np-examples` runs
- **THEN** it reports the number of held-out structures and spectra (50 and 243 on 2026-11-16, metric-key folds)

## ADDED Requirements

### Requirement: Evaluation protocols
`python -m casmi evaluate` SHALL support two protocols. `class1` hides only the query libraries' spectra of the held-out fold, so other libraries' spectra of the same structures stay searchable, as for a class-1 test molecule measured anew. `disjoint` hides every spectrum of the fold's structures, as for class 2 and 3. Results SHALL be reported separately for queries whose structure keeps library spectra and for those that keep none.

#### Scenario: Class-1 protocol keeps other libraries
- **WHEN** fold F is held out from `enveda-np-examples` under `class1`
- **THEN** that library's spectra of fold-F structures are hidden and their `gnps` (or any other library's) spectra remain searchable

#### Scenario: Disjoint protocol
- **WHEN** fold F is held out under `disjoint`
- **THEN** no spectrum of a fold-F structure is searchable, and library search can only score through other structures
