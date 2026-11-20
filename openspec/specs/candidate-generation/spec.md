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
