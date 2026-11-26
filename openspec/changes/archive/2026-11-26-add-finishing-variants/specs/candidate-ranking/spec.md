## ADDED Requirements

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
