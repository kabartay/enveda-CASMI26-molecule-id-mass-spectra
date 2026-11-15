# architecture Specification

## Purpose
Defines how the code is organised so generators, rankers and data sources can be swapped behind ports and the same pipeline runs locally and in the Kaggle notebook.

## Requirements

### Requirement: Inward dependencies only
The package SHALL have four layers, domain, application, adapters and interfaces, and a module SHALL import only its own layer and layers inside it. Domain and application SHALL import nothing outside the standard library and numpy.

#### Scenario: A domain module imports RDKit
- **WHEN** a module under `casmi/domain/` imports `rdkit`, `polars` or any `casmi.adapters` module
- **THEN** `pytest tests/test_architecture.py` fails and names the module and import

### Requirement: Behaviour behind ports
Use cases SHALL reach structure keys, query and reference spectra, candidate generation, re-ranking and submission output only through the Protocols in `casmi/application/ports.py`.

#### Scenario: A new candidate source
- **WHEN** a new way of proposing candidates is added
- **THEN** it is an adapter implementing `CandidateGenerator` and is wired in `casmi/interfaces/`, with no change to `IdentifyMolecules`

### Requirement: One composition root
Adapters SHALL be constructed and wired only in `casmi/interfaces/` (CLI and notebook), and the data directory SHALL come from `CASMI_DATA`, defaulting to `data/raw`.

#### Scenario: Running on Kaggle
- **WHEN** the notebook sets `CASMI_DATA` to the competition input mount
- **THEN** the same commands run without code changes
