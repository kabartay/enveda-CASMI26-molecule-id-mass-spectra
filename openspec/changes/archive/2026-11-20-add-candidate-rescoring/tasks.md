## 1. Options (built, off by default)

- [x] 1.1 A1 entropy similarity. Verify: `pytest tests/domain/test_peaks.py`: passed 2026-11-17; class1 +0.018 (CI +0.003 to +0.035), folds 1, 4 lose: not adopted
- [x] 1.2 A2 mass offset. Verify: `pytest tests/adapters/test_library_search.py`; offset measured +1.54 ppm; class1 -0.002: not adopted for class1
- [x] 1.3 A3 analogue propagation. Verify: `pytest tests/adapters/test_analogs.py`: passed
- [x] 1.4 A4 fragment explanation. Verify: `pytest tests/adapters/test_fragments.py`: passed
- [x] 1.5 A5 fingerprint MLP. Verify: `pytest tests/adapters/test_fingerprint_model.py` (finite-difference gradients): passed
- [x] 1.6 A6 learned ranker. Verify: `pytest tests/adapters/test_learned_ranker.py`: passed
- [x] 1.7 A7 leader-safe rank 1. Verify: `pytest tests/application/test_leader.py`: passed
- [x] 1.8 A8 PubChemLite. Verify: `pytest tests/adapters/test_pool_retrieval.py`: passed
- [x] 1.9 A9 external MassBank. Verify: `pytest tests/adapters/test_external_library.py`: passed
- [x] 1.10 A10 in-batch network. Verify: `pytest tests/adapters/test_network.py`: passed

## 2. Checks (adoption rule, np-examples, 5 folds)

- [x] 2.1 A2, A3, A4, A3+A4, A6 on disjoint + pool (`scripts/experiments/pool_checks.sh`): A2 +0.012, A3 +0.011, A4 +0.021, A3+A4 +0.032 all ADOPT; A6 on disjoint alone is a protocol artefact (DESIGN.md 2026-11-17), decided on the mixed set in 2.2
- [x] 2.2 A7 on the mixed class1 + disjoint set (`pool_checks_2.sh`): A6 0.554 -> 0.825 ADOPT (class1 0.906 -> 0.893); A7 tau 0.8 -0.036, tau 0.9 -0.019: not adopted
- [x] 2.3 A8 candidates and popularity weights (`pool_checks_3.sh`): candidates alone -0.0002; popularity 0.1 +0.059, 0.3 +0.062: ADOPT 0.1
- [x] 2.4 A9 class1 non-regression, A10 class1 and disjoint (`pool_checks_4.sh`): A9 class1 unchanged (kept, LB decides); A10 class1 +0.001 (no harm), disjoint +0.016 ADOPT
- [x] 2.5 A5 Kaggle CPU training run (record time); A5 alone and with A3+A4 (`pool_checks_5.sh`): 7,255 s on Kaggle CPU; alone -0.002, with A3+A4 -0.024, as A6 feature +0.004 (folds lose): not adopted

## 3. Adopt and submit

- [x] 3.1 Combine the adopted options; retrain A6 on their dump; record in DESIGN.md: mixed 0.904 (class1 0.912, disjoint 0.897); A10 after A6 -0.010, dropped
- [x] 3.2 Kaggle dry run with the adopted pipeline; owner approves; submit; record public LB: 0.219 (2026-11-17)

## 4. Docs

- [x] 4.1 DESIGN.md results rows; ARCHITECTURE.md lists the new adapters and commands; SUBMISSION.md inputs
