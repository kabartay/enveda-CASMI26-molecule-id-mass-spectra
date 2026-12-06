## 1. Probe

- [x] 1.1 Fingerprint order inside the tier window. Verify: `scripts/experiments/tier_fp_probe.py` (2026-12-04: doc top 100 84.0%, + fp top 100 outside 90.0%, every fold gains; 0.5 s per molecule)

## 2. Candidates

- [x] 2.1 `StructureScorer` port, `FingerprintSelector`, `TierGenerator` fingerprint shortlist and features. Verify: `.venv/bin/python -m pytest tests/adapters/test_pubchem_tier.py tests/test_architecture.py` (2026-12-04: 18 passed)
- [x] 2.2 `--tier-fp-top-n`, `--rank-depth` in `predict` and `evaluate`; defaults leave the pipeline unchanged. Verify: `.venv/bin/python -m pytest` (2026-12-04: 141 passed, 1 skipped)
- [x] 2.3 Time per molecule at the chosen depth on one fold. Verify: evaluate log (2026-12-04: depth 300, fold 0 disjoint 4.6 s/molecule, peak RSS 7.4 GB; median 209 candidates per molecule)
- [x] 2.4 Protocol `outside`: the fold's answers removed from the pool, so training dumps hold tier answers (the disjoint dump held none: every np-examples answer is in our pool). Verify: `pytest tests/adapters/test_pool_retrieval.py` (fold 0: 48 of 50 answers from the tier)

## 3. Ranker

- [x] 3.1 Dumps (class1, disjoint, outside), ranker trained on them without documentation features, compare c1+d against mix-fp2-noprior; class 1 does not lose. Verify: `scripts/experiments/fp_tier_ranker.sh`, `runs/fp-tier-ranker.log` (2026-12-05: c1+d -0.0134, CI -0.0306 to +0.0024; class1 -0.0128, CI -0.0289 to +0.0018; outside 0.836; in-pool loss not significant, gain only measurable on the LB)

## 4. Kaggle

- [x] 4.1 Submission notebook constants; private upload of the ranker; owner-approved arm(s); public LB in `docs/DESIGN.md` (2026-12-06: v13 public 0.246 against net35 0.291; line stopped, constants reset to net35)

## 5. Documentation

- [x] 5.1 DESIGN.md results and findings; SUBMISSION.md settings (2026-12-06: results row and finding recorded)
