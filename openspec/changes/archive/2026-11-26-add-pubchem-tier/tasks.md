## 1. Tier generator

- [x] 1.1 `PubChemTier`, `TierGenerator`, `TierAnnotator`; `--tier`, `--tier-top-n`. Verify: `.venv/bin/python -m pytest tests/adapters/test_pubchem_tier.py` (2026-11-25: 5 passed)
- [x] 1.2 Recall and speed probe. Verify: `scripts/experiments/tier_probe.py` (2026-11-25: answer in window 96.8%, documentation top 100 84.0%, 0.82 s per molecule)
- [x] 1.3 Local run on the visible test with the shipped pipeline. Verify: every file passes `check-submission` (2026-11-26: OK; 8.6 new structures per list, rank 2 changed in 144 of 400, 2,059 s, 3.6 GB peak)
- [x] 1.4 Ranker retrained with tier candidates. Verify: `scripts/experiments/tier_ranker.sh`, compare in `runs/tier-ranker.log` (2026-11-26: +0.0036, CI -0.0095 to +0.0170, two folds lose; not adopted)

## 2. Kaggle

- [x] 2.1 The fast commit opens the tier from the Kaggle mount and prints its size. Verify: commit log (2026-11-26, casmi26-submit v12: tier rows 105875489)
- [x] 2.2 Owner-approved tier arm(s) on the public LB; result in `docs/DESIGN.md` (2026-11-26: tier100 0.229 vs v8 0.289)

## 3. Documentation

- [x] 3.1 DESIGN.md results; SUBMISSION.md inputs table (the attached dataset and its licence) (2026-11-26)
