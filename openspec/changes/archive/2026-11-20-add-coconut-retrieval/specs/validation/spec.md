## ADDED Requirements

### Requirement: Disjoint protocol with an external pool
Under the `disjoint` protocol the evaluation SHALL hide the held-out fold's structures from the training library and from the training part of the candidate pool, and SHALL keep external-pool structures, as for a class-2 test molecule.

#### Scenario: Held-out structure also in COCONUT
- **WHEN** a held-out structure is in COCONUT
- **THEN** it can still be proposed by the pool generator, but never by library search
