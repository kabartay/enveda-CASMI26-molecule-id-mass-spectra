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
