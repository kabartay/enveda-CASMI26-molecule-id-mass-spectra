## Why

Folds are hashed on the shipped `inchikey14`, but the metric matches on the tautomer-canonical key.
On 2,000 training structures the two disagree for 108 (5.4%, MEASURED 2026-11-16). Two tautomers that
the metric treats as one answer can therefore sit in different folds: one is held out while the other
stays in the search library, so held-out MRR is optimistic for those structures, and a query's
"answer" key can differ from the key its references carry.

## What Changes

- Build a cache `data/cache/structure_keys.parquet` (normalized_smiles -> metric key, formula,
  monoisotopic mass) once over the 275,810 training structures.
- `ParquetReferenceSource` fills `Structure.ik14` with the metric key from the cache, and folds
  hash that key.

## Non-goals

No change to the metric itself, the fold count or the salt.

## Falsified by

Not a modelling change. Rejected if the cache disagrees with `RdkitKeyer.key` on a 2,000-row sample.

## Cost

ESTIMATED under 1 CPU hour for 275,810 RDKit canonicalisations; cache size ESTIMATED under 50 MB.

## Capabilities

### New Capabilities
None.

### Modified Capabilities
- `validation`: folds hash the metric key instead of the shipped `inchikey14`.

## Impact

`casmi/adapters/parquet_spectra.py`, a new cache builder in `casmi/interfaces/cli.py`, docs/DATA.md.
