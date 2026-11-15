## 1. Generator

- [ ] 1.1 Reference index: neutral mass per structure (from formula via the key cache of `fold-on-metric-key`), mass-sorted per mode. Verify: unit test on a tiny parquet
- [ ] 1.2 `LibrarySearchGenerator` with ppm window, cleaning config, cosine floor, max aggregation. Verify: `pytest tests/adapters/test_library_search.py`
- [ ] 1.3 Mass-only fallback. Verify: unit test with no peak overlap

## 2. Evaluation

- [ ] 2.1 `python -m casmi evaluate --generator library --fold 0` on held-out timsTOF structures (enveda-np-examples and enveda-180); record MRR, recall@25, time, peak RSS
- [ ] 2.2 Sweep ppm window (5, 10, 20) and aggregation (max, sum of top-3) on fold 0 only; pick one, then run folds 1-4 with it
- [ ] 2.3 Record class-1 versus class-2 behaviour: MRR when the query structure has other-library spectra versus none

## 3. Submission

- [ ] 3.1 Kaggle notebook (offline, rdkit wheel dataset, code as a private dataset); dry run on the visible test under 9 h
- [ ] 3.2 Owner approves; submit; record public LB

## 4. Docs

- [ ] 4.1 docs/DESIGN.md results and decision row; docs/ARCHITECTURE.md lists the new adapter
