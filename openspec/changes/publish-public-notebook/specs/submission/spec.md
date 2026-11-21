## ADDED Requirements

### Requirement: Public notebook trains derived models in its run
The public notebook SHALL train every model derived from the competition data inside its own run and SHALL attach only public inputs that contain nothing derived from the competition data.

#### Scenario: Inputs of the public notebook
- **WHEN** the public notebook's attached datasets are listed
- **THEN** they are the competition data, the public code dataset and the public external-data dataset, and none holds a ranker, a fingerprint model or a cache built from the competition data

### Requirement: GPU fingerprint trainer matches the reference
The torch fingerprint trainer SHALL write models in the numpy model's format, and their fingerprint-only MRR SHALL be within 0.02 of the numpy trainer's on the same folds and settings.

#### Scenario: Parity check
- **WHEN** fold models are trained by both trainers with the same settings
- **THEN** both load in `FingerprintMLP` and their fingerprint-only MRR on the disjoint dump differ by at most 0.02
