## ADDED Requirements

### Requirement: PubChem tier candidates
With a tier folder, prediction SHALL add, per molecule, up to N tier structures from the query's neutral-mass windows,
best documented first, leaving out keys the candidate pool can already propose; tier files SHALL be read as plain
arrays without unpickling.

#### Scenario: Shortlist
- **WHEN** the tier holds more than N rows in a molecule's windows
- **THEN** the N rows with the highest documentation are proposed, ties broken by smaller mass error

#### Scenario: Already in the pool
- **WHEN** a tier row's key is one the pool can propose for this run
- **THEN** the tier does not propose it again

#### Scenario: Documentation on every candidate
- **WHEN** a candidate's key is found among the rows of the molecule's windows
- **THEN** the candidate carries that row's documentation as `tier_popularity`, whatever generator proposed it
