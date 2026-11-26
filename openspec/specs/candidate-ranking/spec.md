# candidate-ranking Specification

## Purpose
TBD - created by archiving change add-candidate-rescoring. Update Purpose after archive.

## Requirements

### Requirement: Validation-safe rescoring
Every rescoring channel that uses training data SHALL, during validation, see only what the fold's mask allows: analogue representatives come from allowed spectra, fingerprint models exclude the held-out fold's structures, and learned rankers are scored leave-one-fold-out.

#### Scenario: Held-out structure as its own analogue
- **WHEN** the fold's mask hides every spectrum of a structure
- **THEN** that structure is never an analogue for any query of that fold

#### Scenario: Fingerprint model for a held-out fold
- **WHEN** queries of fold F are scored with the fingerprint model
- **THEN** the model used was trained without any structure of fold F

### Requirement: Options off by default
Each rescoring option SHALL leave the pipeline unchanged when its weight is zero or its flag is absent.

#### Scenario: Default evaluation
- **WHEN** `evaluate` runs without rescoring options
- **THEN** its predictions equal those of the library search and pool merge alone

### Requirement: Finishing variants
`predict` SHALL write, for every requested variant, a submission finished from the same candidate lists as the main
file, and the main file SHALL be the same as without variants.

#### Scenario: Leader kept by the tail prior
- **WHEN** a variant has a tail prior
- **THEN** the candidate at rank 1 before the prior is at rank 1 after it

#### Scenario: Leader pin
- **WHEN** a variant has `tau` and the best library match of a molecule has a cosine of at least `tau`
- **THEN** that match is at rank 1 in the variant's file

#### Scenario: Unknown key
- **WHEN** a variant specification has a key other than tau, tail, feat or lam
- **THEN** `predict` stops with an error naming it
