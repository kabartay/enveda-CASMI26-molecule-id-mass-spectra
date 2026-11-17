## Why

The adopted pipeline scored 0.904 on the mixed np-examples check and 0.219 on the public LB (2026-11-17). A public
pipeline with the same three steps reports 0.266, so the check set rewards something the hidden test does not:
np-examples are well-known, well-annotated COCONUT compounds, and the ranker leans on popularity, COCONUT entries
and annotation level. A5 was rejected by the same check, while public notebooks gain +0.03 to +0.07 on the LB from
a fingerprint model. Offline decisions need a check that tracks the LB.

## What Changes

- `train-ranker --drop-feature` trains the ranker on a subset of features (ablations); saved models carry their
  own feature list and `predict` uses it.
- A5 can feed the ranker as a feature only (`--fp-weight 0` with a model).
- LB ablation A: ranker without score, popularity, COCONUT entries, annotation level, annotation types and the
  PubChemLite flag (`ranker-noprior`).
- LB ablation B: the adopted ranker plus the A5 `fp_ll` feature (`ranker-fp`).
- An LB-calibrated check set (step 6): queries and weights chosen so offline MRR orders the submitted pipelines
  as the LB does.

## Non-goals

Tuning to the public LB beyond choosing between pipelines; GPU models.

## Falsified by

If neither ablation moves the LB by more than one public rank step (about 0.004), the feature-bias explanation is
wrong and the gap lies in candidate recall instead.

## Cost

Each LB ablation: about 95 min of Kaggle CPU plus about 95 min of scoring, and 1 of 5 daily submissions.
Ablation B needs two local evaluations with the fingerprint model (about 1 h).
