## 1. Key cache

- [x] 1.1 `python -m casmi build-key-cache --workers 6` writes data/cache/structure_keys.parquet. Result: 277,566 SMILES (= unique `normalized_smiles` in train), 0 without key, 660 s wall / 2,572 s CPU, 0.47 GB peak RSS, 10 MB (MEASURED 2026-11-16)
- [x] 1.2 Shipped versus metric key (`scripts/experiments/key_mismatch.py`, output docs/experiments/key_mismatch_2026-11-16.txt): 4,467 SMILES (1.6%) differ; 275,810 shipped keys -> 274,195 metric keys; 1,541 metric keys merge 3,167 shipped keys; 11 shipped keys split across >1 metric key; 1,265 merged groups were split across folds under shipped-key folds; 3,520 of 275,821 pairs change fold. Recorded in docs/DATA.md

## 2. Use it

- [x] 2.1 `ParquetReferenceSource(structures=StructureCache)` sets `Structure.ik14` to the metric key and fills the mass. Verify: `pytest tests/adapters/test_structure_cache.py` (300 streamed rows equal `ik14(smiles)`, fold exclusion on the metric key; 47 tests pass)
- [x] 2.2 `holdout-stats --fold 0 --library enveda-np-examples` with the cache: 50 structures, 243 spectra (was 245 with shipped-key folds); 5.1 GB peak RSS

## 3. Docs

- [x] 3.1 docs/DESIGN.md decision row and findings; docs/DATA.md key section; docs/ARCHITECTURE.md lists `structure_cache.py`
