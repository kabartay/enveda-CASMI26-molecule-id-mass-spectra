## ADDED Requirements

### Requirement: Fingerprint-selected tier candidates
With a tier folder, a fingerprint model and a fingerprint shortlist size K above zero, prediction SHALL also propose,
per molecule, the K tier rows of the query's windows with the highest fingerprint score among those outside the
documentation shortlist, leaving out keys the candidate pool can already propose; with K zero the tier behaves as before.

#### Scenario: Shortlist outside documentation
- **WHEN** a window row is not among the N best documented and is among the K best by fingerprint score of the rest
- **THEN** it is proposed, with its fingerprint score as `fp_ll` and its window ranks as `tier_fp_rank` and `tier_doc_rank`

#### Scenario: Fold models in validation
- **WHEN** queries of fold F are evaluated
- **THEN** the fingerprint shortlist uses the model trained without fold F

### Requirement: Ranking depth
Prediction and evaluation SHALL take a ranking depth D that sets how many candidates reach the learned ranker and how
many pool candidates get fragment and fingerprint scores; without it the depths stay 200, 100 and 200.

#### Scenario: Deeper lists
- **WHEN** D is 300 and a molecule has 280 candidates
- **THEN** all 280 reach the ranker, each pool candidate with fragment and fingerprint features
