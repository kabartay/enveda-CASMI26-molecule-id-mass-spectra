## 1. Pool

- [x] 1.1 `build-coconut-cache`: metric key, formula, mass, NP-likeness, curation level per COCONUT row; dedupe on the metric key; record rows, unparsed, time. Verify: `pytest tests/adapters/test_coconut.py` (a five-row CSV fixture with a salt, a tautomer pair and an unparsable SMILES): passed 2026-11-17; 738,793 rows, 5 without key, 473,151 keys, 15,221 s
- [x] 1.2 Recall ceiling on metric keys (replaces the InChIKey proxy): share of np-examples, riken, mona, msdial structures in the pool. Verify: `scripts/experiments/candidate_recall_ceiling.py --metric-keys`: np-examples 0.996, riken 0.793, mona 0.816, msdial 0.804, enveda-180 0.000

## 2. Generator

- [x] 2.1 `PoolRetrievalGenerator` with ppm window, prior score, exclusion mask. Verify: `pytest tests/adapters/test_pool_retrieval.py`: passed
- [x] 2.2 Merge with library search (library candidates above the floor first; one slot per key). Verify: `pytest tests/application/test_identify_evaluate.py`: passed

## 3. Evaluation

- [x] 3.1 `evaluate --protocol disjoint --generators library,pool` on np-examples, 5 folds: MRR, recall@25, window size, time: MRR 0.172, recall@25 0.672, 0.84 s/molecule
- [x] 3.2 Prior variants (each alone, then combined) under the adoption rule (popularity A8 adopted offline; then the LB ablations v3-v7 in `add-lb-calibration` showed the offline rule cannot judge prior variants: fame features gain offline and lose on the LB; v5's prior kept)
- [x] 3.3 `class1` MRR does not drop (adoption rule against 0.900): 0.900 -> 0.903, no fold drops

## 4. Submission

- [x] 4.1 COCONUT cache as a private Kaggle dataset (owner approves); notebook attaches it; dry run: casmi-extra (private), kernel v3, output identical to local
- [x] 4.2 Owner approves; submit; record public LB: 0.219 (2026-11-17)

## 5. Docs

- [x] 5.1 DESIGN.md decision and results rows; ARCHITECTURE.md lists the new adapters; DATA.md describes the COCONUT cache
