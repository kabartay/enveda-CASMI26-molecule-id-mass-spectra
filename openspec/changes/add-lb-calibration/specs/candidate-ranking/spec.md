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
