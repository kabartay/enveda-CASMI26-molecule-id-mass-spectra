## ADDED Requirements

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
