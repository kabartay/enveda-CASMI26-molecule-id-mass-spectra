## Why

Public notebooks reach 0.48-0.49 with channels this entry lacks; their version history credits
analogue propagation, fragment explanation, a spectrum-to-fingerprint model and a learned ranker
with most of the step from 0.16 to 0.34 (docs/DESIGN.md 5a). Retrieval (`add-coconut-retrieval`) puts
the answer into the list; these channels decide where in the list it lands.

## What Changes

Each idea is re-implemented here (no public-notebook code or assets) as an option that is off by
default, and is switched on only through the adoption rule:

- A1 entropy similarity; A2 timsTOF mass offset (library search and pool).
- A3 analogue propagation, A4 fragment explanation, A5 spectrum-to-fingerprint MLP (numpy, trained on a
  private Kaggle CPU kernel, one model per excluded fold), A8 PubChemLite popularity: pool rescoring.
- A6 LightGBM lambdarank on dumped candidate features, scored leave-one-fold-out.
- A7 leader-safe rank 1; A9 external MassBank library (permissive licences only); A10 in-batch
  molecular network.

## Non-goals

Forward spectrum models (GPU), the CC BY-NC-SA public asset collection, tuning public pipelines.

## Falsified by

Any option whose paired gain CI includes zero or that loses a fold stays off. The change as a whole is
dropped if, with every adopted option, the disjoint np-examples MRR does not beat the prior-only pool.

## Cost

MEASURED for A5: one training step 0.25 s; about 3 h per Kaggle CPU run (six models). Fragment
explanation about 0.1 s per candidate. Evaluations run locally under heavy machine load.

## Capabilities

### New Capabilities
- `candidate-ranking`: rescoring and ordering of merged candidates.

## Impact

New adapters `fragments`, `analogs`, `learned_ranker`, `fingerprint_model`, `pubchemlite`,
`external_library`, `network`; `application/leader.py`; CLI options on `evaluate` and `predict`;
`train-ranker`, `train-fingerprint`, `build-external-index`; Kaggle kernel `notebooks/train_fp`.
