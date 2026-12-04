## 1. Probe

- [x] 1.1 Fingerprint order inside the tier window. Verify: `scripts/experiments/tier_fp_probe.py` (2026-12-04: doc top 100 84.0%, + fp top 100 outside 90.0%, every fold gains; 0.5 s per molecule)

## 2. Candidates

- [x] 2.1 `StructureScorer` port, `FingerprintSelector`, `TierGenerator` fingerprint shortlist and features. Verify: `.venv/bin/python -m pytest tests/adapters/test_pubchem_tier.py tests/test_architecture.py` (2026-12-04: 18 passed)
- [x] 2.2 `--tier-fp-top-n`, `--rank-depth` in `predict` and `evaluate`; defaults leave the pipeline unchanged. Verify: `.venv/bin/python -m pytest` (2026-12-04: 141 passed, 1 skipped)
- [ ] 2.3 Time per molecule at the chosen depth on one fold. Verify: evaluate log

## 3. Ranker

- [ ] 3.1 Dumps, ranker trained on them, compare against mix-fp2-noprior; class 1 does not lose. Verify: `runs/fp-tier-ranker.log`

## 4. Kaggle

- [ ] 4.1 Submission notebook constants; private upload of the ranker; owner-approved arm(s); public LB in `docs/DESIGN.md`

## 5. Documentation

- [ ] 5.1 DESIGN.md results and findings; SUBMISSION.md settings
