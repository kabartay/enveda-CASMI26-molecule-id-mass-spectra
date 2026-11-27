## 1. Ranker feature subsets

- [x] 1.1 `feature_names(drop)`, `train(..., drop)`, `cross_fold(..., drop)`; models save their own feature list. Verify: `pytest tests/adapters/test_learned_ranker.py`
- [x] 1.2 `train-ranker --drop-feature`; `--fp-weight 0` adds `fp_ll` as a feature only. Verify: `ruff check casmi`

- [x] 1.3 Rank features give ties one rank (`--rank-ties min`, recorded in `ranker.json`; older rankers load as `ordinal`); `--prior NAME=WEIGHT` overrides pool prior weights. Verify: `pytest tests/adapters/test_learned_ranker.py tests/test_cli_prior.py`

## 2. LB ablations

- [x] 2.1 Ablation A (`ranker-noprior`): offline mixed MRR, Kaggle run, owner-approved submission, public LB
- [x] 2.2 Ablation B (`ranker-fp`, `scripts/experiments/lb_ablation_fp.sh`): offline mixed MRR, Kaggle run, submission, public LB

## 3. LB-calibrated check

- [x] 3.1 Test whether a subset or weighting of np-examples orders v2-v5 as the LB does; record in DESIGN.md (2026-11-18: it cannot; every np-examples answer is a studied compound. Owner chose the LB as the class-2 judge, offline check for class 1 only)
- [x] 3.2 Ablation C (`scripts/experiments/lb_ablation_c.sh`, `ranker-c`): shared rank ties, ranker without the studied-compound marks, pool prior without fame; offline mixed MRR, Kaggle run, owner-approved submission, public LB
- [x] 3.3 Re-decide A1, A5 (as a candidate source), A10 and spectrum_mean: class-1 effects offline, class-2 effects on the LB (2026-11-27: none adopted; DESIGN.md)

## 4. Documentation

- [x] 4.1 DESIGN.md results rows; SUBMISSION.md notebook settings (RANKER, FP_MODEL)
