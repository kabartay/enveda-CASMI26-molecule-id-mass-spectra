## 1. Key cache

- [ ] 1.1 `python -m casmi build-key-cache` writes data/cache/structure_keys.parquet; record time and size. Verify: row count = unique `normalized_smiles` in train
- [ ] 1.2 Count structures whose shipped `inchikey14` maps to more than one metric key and vice versa; record in docs/DATA.md

## 2. Use it

- [ ] 2.1 `ParquetReferenceSource` sets `Structure.ik14` to the metric key. Verify: `pytest tests/adapters` with a check that 2,000 sampled rows equal `RdkitKeyer.key`
- [ ] 2.2 Re-run `holdout-stats --fold 0 --library enveda-np-examples`; record the new counts

## 3. Docs

- [ ] 3.1 docs/DESIGN.md decision row; docs/DATA.md key section
