## ADDED Requirements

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
