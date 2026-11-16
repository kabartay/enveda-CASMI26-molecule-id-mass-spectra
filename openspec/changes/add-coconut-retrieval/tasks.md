## 1. Pool

- [ ] 1.1 `build-coconut-cache`: metric key, formula, mass, NP-likeness, curation level per COCONUT row; dedupe on the metric key; record rows, unparsed, time. Verify: `pytest tests/adapters/test_coconut.py` (a five-row CSV fixture with a salt, a tautomer pair and an unparsable SMILES)
- [ ] 1.2 Recall ceiling on metric keys (replaces the InChIKey proxy): share of np-examples, riken, mona, msdial structures in the pool. Verify: `scripts/experiments/candidate_recall_ceiling.py --metric-keys`

## 2. Generator

- [ ] 2.1 `PoolRetrievalGenerator` with ppm window, prior score, exclusion mask. Verify: `pytest tests/adapters/test_pool_retrieval.py`
- [ ] 2.2 Merge with library search (library candidates above the floor first; one slot per key). Verify: `pytest tests/application/test_identify_evaluate.py`

## 3. Evaluation

- [ ] 3.1 `evaluate --protocol disjoint --generators library,pool` on np-examples, 5 folds: MRR, recall@25, window size, time
- [ ] 3.2 Prior variants (each alone, then combined) under the adoption rule
- [ ] 3.3 `class1` MRR does not drop (adoption rule against 0.900)

## 4. Submission

- [ ] 4.1 COCONUT cache as a private Kaggle dataset (owner approves); notebook attaches it; dry run
- [ ] 4.2 Owner approves; submit; record public LB

## 5. Docs

- [ ] 5.1 DESIGN.md decision and results rows; ARCHITECTURE.md lists the new adapters; DATA.md describes the COCONUT cache
