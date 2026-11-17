## 1. Ranker feature subsets

- [x] 1.1 `feature_names(drop)`, `train(..., drop)`, `cross_fold(..., drop)`; models save their own feature list. Verify: `pytest tests/adapters/test_learned_ranker.py`
- [x] 1.2 `train-ranker --drop-feature`; `--fp-weight 0` adds `fp_ll` as a feature only. Verify: `ruff check casmi`

## 2. LB ablations

- [ ] 2.1 Ablation A (`ranker-noprior`): offline mixed MRR, Kaggle run, owner-approved submission, public LB
- [ ] 2.2 Ablation B (`ranker-fp`, `scripts/experiments/lb_ablation_fp.sh`): offline mixed MRR, Kaggle run, submission, public LB

## 3. LB-calibrated check

- [ ] 3.1 From the LB results of v2-v5, choose a query set and weights whose offline MRR orders those pipelines as the LB does; record in DESIGN.md
- [ ] 3.2 Re-decide A1, A5, A10 and spectrum_mean on it

## 4. Documentation

- [ ] 4.1 DESIGN.md results rows; SUBMISSION.md notebook settings (RANKER, FP_MODEL)
