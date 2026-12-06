# candidate-generation Specification

## Purpose
Defines how candidate structures are proposed for a query molecule from labelled reference spectra.

## Requirements

### Requirement: Library search by mass and cosine
For each query spectrum, the library generator SHALL consider references of the same ionisation mode whose structure's neutral mass is within the configured ppm window of the neutral mass implied by the query's precursor m/z and adduct, score each by cosine similarity of cleaned peaks, and score each structure by aggregating over all of the query's spectra.

#### Scenario: Identical spectrum in the library
- **WHEN** the library holds a reference of the query's structure with the same adduct and identical peaks
- **THEN** that structure is ranked first

### Requirement: Mass-only fallback
When no reference passes the cosine floor, the generator SHALL still return structures in the mass window, ranked by their number of reference spectra.

#### Scenario: No peak overlap
- **WHEN** a query shares no peaks with any reference in its mass window
- **THEN** the candidates are the window's structures, most-measured first

### Requirement: Retrieval from a structure pool
The pool generator SHALL propose every pool structure whose neutral mass is within the configured ppm window of the neutral mass implied by a query spectrum's precursor m/z and adduct, keyed by the metric key, and SHALL score them by a prior that uses no spectra.

#### Scenario: Structure only in the external pool
- **WHEN** a query's structure has no training spectra but is in COCONUT
- **THEN** it is among the pool generator's candidates for that query

#### Scenario: Excluded structures
- **WHEN** an exclusion mask hides a training structure that is not in COCONUT
- **THEN** the pool generator never proposes it

### Requirement: Merging generators
The pipeline SHALL rank library-search candidates whose score passes the cosine floor above pool candidates, and SHALL keep one slot per metric key.

#### Scenario: Same structure from both generators
- **WHEN** library search and the pool both propose a structure
- **THEN** it appears once, at the library-search rank

### Requirement: PubChem tier candidates
With a tier folder, prediction SHALL add, per molecule, up to N tier structures from the query's neutral-mass windows,
best documented first, leaving out keys the candidate pool can already propose; tier files SHALL be read as plain
arrays without unpickling.

#### Scenario: Shortlist
- **WHEN** the tier holds more than N rows in a molecule's windows
- **THEN** the N rows with the highest documentation are proposed, ties broken by smaller mass error

#### Scenario: Already in the pool
- **WHEN** a tier row's key is one the pool can propose for this run
- **THEN** the tier does not propose it again

#### Scenario: Documentation on every candidate
- **WHEN** a candidate's key is found among the rows of the molecule's windows
- **THEN** the candidate carries that row's documentation as `tier_popularity`, whatever generator proposed it

### Requirement: Fingerprint-selected tier candidates
With a tier folder, a fingerprint model and a fingerprint shortlist size K above zero, prediction SHALL also propose,
per molecule, the K tier rows of the query's windows with the highest fingerprint score among those outside the
documentation shortlist, leaving out keys the candidate pool can already propose; with K zero the tier behaves as before.

#### Scenario: Shortlist outside documentation
- **WHEN** a window row is not among the N best documented and is among the K best by fingerprint score of the rest
- **THEN** it is proposed, with its fingerprint score as `fp_ll` and its window ranks as `tier_fp_rank` and `tier_doc_rank`

#### Scenario: Fold models in validation
- **WHEN** queries of fold F are evaluated
- **THEN** the fingerprint shortlist uses the model trained without fold F

### Requirement: Ranking depth
Prediction and evaluation SHALL take a ranking depth D that sets how many candidates reach the learned ranker and how
many pool candidates get fragment and fingerprint scores; without it the depths stay 200, 100 and 200.

#### Scenario: Deeper lists
- **WHEN** D is 300 and a molecule has 280 candidates
- **THEN** all 280 reach the ranker, each pool candidate with fragment and fingerprint features
