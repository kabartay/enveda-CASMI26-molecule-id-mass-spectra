# submission Specification

## Purpose
Defines the submission file and the checks that keep it from being rejected by Kaggle.

## Requirements

### Requirement: Valid file
The submission SHALL have columns `molecule_id,smiles`, exactly one row per test molecule, and 1 to 25 non-blank guesses per molecule joined by `;`, best first.

#### Scenario: Too many guesses
- **WHEN** a molecule has 26 guesses
- **THEN** writing fails with `SubmissionError` before any file is written

### Requirement: Distinct keys and fallback
Each ranked list SHALL hold distinct identity keys (a repeated key cannot score), and a molecule with no candidates SHALL get the fallback guess `C` so the file stays valid.

#### Scenario: No generator
- **WHEN** `python -m casmi predict` runs with no candidate generators
- **THEN** it writes 400 rows that `python -m casmi check-submission` accepts

### Requirement: Public notebook inputs
The public notebook SHALL attach only public inputs: the competition data, the public code dataset, the public external-data dataset and the public models dataset. None of them SHALL hold raw competition data or a cache built from it, and the models dataset SHALL carry the CC BY-NC 4.0 terms with attribution to the competition data.

#### Scenario: Inputs of the public notebook
- **WHEN** the public notebook's attached datasets are listed
- **THEN** they are the competition data and the three public casmi datasets, no file in them is a competition-data cache, and the models dataset's licence is CC BY-NC 4.0

### Requirement: GPU fingerprint trainer matches the reference
The torch fingerprint trainer SHALL write models in the numpy model's format, and their fingerprint-only MRR SHALL be within 0.02 of the numpy trainer's on the same folds and settings.

#### Scenario: Parity check
- **WHEN** fold models are trained by both trainers with the same settings
- **THEN** both load in `FingerprintMLP` and their fingerprint-only MRR on the disjoint dump differ by at most 0.02
