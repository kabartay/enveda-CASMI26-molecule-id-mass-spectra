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

### Requirement: Ranker feature subsets
The learned ranker SHALL train on a named subset of its features when asked, and saved models SHALL record the features they use so that prediction reads exactly those columns.

#### Scenario: Dropped feature
- **WHEN** `train-ranker` runs with `--drop-feature X`
- **THEN** neither X nor its gap and rank forms are model inputs, and the saved feature list omits them

#### Scenario: Unknown feature
- **WHEN** a dropped feature name is not one the ranker computes
- **THEN** training stops with an error naming it

### Requirement: Fingerprint score as a feature only
A fingerprint model given with weight zero SHALL add its `fp_ll` feature to pool candidates without changing their scores.

#### Scenario: Weight zero
- **WHEN** `predict` or `evaluate` runs with a fingerprint model and `--fp-weight 0`
- **THEN** candidate scores equal those without the model and each pool candidate carries `fp_ll`

### Requirement: Rank features without score-order ties
The learned ranker's rank features SHALL give equal values one rank, and a saved ranker SHALL record the tie rule it was trained with so that prediction builds the same features.

#### Scenario: Constant feature
- **WHEN** a feature has the same value for every candidate of a molecule
- **THEN** its rank feature is the same for every candidate, whatever the candidates' scores

#### Scenario: Ranker saved before the rule was recorded
- **WHEN** a saved ranker has no recorded tie rule
- **THEN** prediction builds its rank features with ordinal ties, as it was trained

### Requirement: Pool prior weights from the command line
`predict` and `evaluate` SHALL accept overrides of individual pool prior weights by name and SHALL refuse unknown names.

#### Scenario: Override
- **WHEN** `--prior annotation=0` is given
- **THEN** the pool prior uses annotation weight 0 and the other weights unchanged
