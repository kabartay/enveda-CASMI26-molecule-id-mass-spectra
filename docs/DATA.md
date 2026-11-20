# Data

## Competition files (`data/raw/`, not in git)

| File | Rows | Notes |
|---|---|---|
| `train.parquet` | 2,539,608 spectra, 275,810 unique `inchikey14` | 3.0 GB, 21 row groups, 18 columns |
| `test.parquet` | 1,213 spectra, 400 molecules | visible copy drawn from train; the hidden set replaces it |
| `sample_submission.csv` | 400 | `CCO` repeated 25 times |

Column definitions: `refs/pages/data-description.md`. Measured counts below come from
`scripts/experiments/inspect_data.py` (full output in `docs/data_first_look.txt`), 2026-11-16.

### Libraries

| `ingest_lib` | Spectra | Structures | Instrument |
|---|---|---|---|
| enveda-180 | 1,153,785 | 182,941 | timsTOF (as test), drug-like screening compounds |
| pluskal_ms2 | 527,581 | 46,821 | Orbitrap, NCE |
| riken | 347,171 | 15,892 | mixed, plant metabolites |
| gnps | 220,849 | 45,750 | mixed, community |
| massbank | 101,727 | 9,180 | mixed |
| mona | 92,416 | 11,681 | mixed |
| spectraverse | 50,933 | 9,631 | mixed |
| msdial | 40,765 | 9,127 | mixed |
| drug_plus | 2,545 | 2,539 | no collision energy |
| enveda-np-examples | 1,184 | 250 | timsTOF, same pipeline as test |
| masaryk | 652 | 416 | standards |

`enveda-np-examples` has 1,184 spectra here; the data page says 1,151. All 250 of its structures also
appear in other libraries.

### Other measured facts

- Ionisation: positive 1,899,640, negative 639,968 spectra. 121 distinct adduct strings in train.
- Visible test adducts: `[M+H]+` 959, `[M-H]-` 193, `[M+CH2O2-H]-` 31, `[M+Na]+` 22, `[M+NH4]+` 4,
  `[M+Cl]-` 2, `[M+K]+` 2.
- Peaks per training spectrum: median 42, 75th percentile 164, max 73,318.
- `|precursor_error_ppm|`: median 1.5, 90th percentile 5.0, 99th percentile 2,884. The tail is wrong
  labels or adducts; filter references (`ParquetReferenceSource(max_abs_ppm=...)`).

## Metric key versus shipped `inchikey14`

The shipped `inchikey14` is the plain InChIKey; the scorer compares the InChIKey14 after removing
stereochemistry and canonicalising the tautomer. Over all 277,566 training SMILES (MEASURED 2026-11-16,
`scripts/experiments/key_mismatch.py`, output in `docs/experiments/key_mismatch_2026-11-16.txt`):

| Fact | Count |
|---|---|
| SMILES whose metric key differs from the shipped key | 4,467 (1.6%) |
| Unique shipped keys / unique metric keys | 275,810 / 274,195 |
| Metric keys that merge several shipped keys (tautomers the scorer treats as one answer) | 1,541, spanning 3,167 shipped keys |
| Shipped keys split across more than one metric key | 11 |
| Merged groups that shipped-key folds had split across folds | 1,265 |

An earlier figure of 5.4% came from the first 2,000 unique keys, which are not a random sample.

Consequences: match, deduplicate and fold on the metric key only. It is cached per SMILES in
`data/cache/structure_keys.parquet` (`python -m casmi build-key-cache`; 660 s with 6 workers, 10 MB),
and `ParquetReferenceSource(structures=...)` uses it.

## Library index

`python -m casmi build-library-index` (MEASURED 2026-11-16, `runs/build-library-index.log`): 2,406,888
spectra of 272,624 structures kept, 52,597,086 peaks after cleaning (21.9 per spectrum on average;
the 1% floor removes most of the raw 158), 1,035 s wall but 167 s CPU (the machine was swapping), peak
RSS 2.5 GB, peak footprint 6.2 GB, 464 MB on disk. Dropped: |precursor error| above 20 ppm or null
(123,800 rows), then 8,920 more with no metric key, no mass or no peaks left after cleaning.

## Memory

Metadata columns alone take ~175 MB in polars. Streaming the whole file in 50,000-row batches to select
one library peaked at 4.8 GB RSS. Never read the peak columns of all rows at once.

## External data

Raw downloads live in `data/external/` (not in git). Each reaches the offline notebook through the private
`casmi-extra` dataset, as a derived file (metric-key cache or slim copy), never as the raw download.

| Source | Version / date | Use | Licence | Size | In the notebook |
|---|---|---|---|---|---|
| RDKit wheel | 2026.3.3 | metric key | BSD-3-Clause | | `casmi-wheels` |
| COCONUT (`coconut_csv_lite-11-2026`) | November 2026 release | class-2 candidate pool, NP-likeness, annotation, entries | CC0 | 738,793 rows, 479,689 InChIKey first blocks | `coconut.parquet`: metric key, formula, mass and prior columns of every structure (`build-coconut-cache`; 15,221 s under load, 473,151 distinct metric keys, 5 rows without a key, 17.6 MB) |
| PubChemLite for Exposomics | 2026-09-25 (Zenodo) | extra candidates and the popularity prior (PubMed and patent counts) | CC BY 4.0 (Schymanski et al., J. Cheminform. 13, 19, 2021) | 469,602 structures | `pubchemlite.parquet`: key, SMILES, mass, PubMed and patent counts, annotation types (12 MB) |
| MassBank | 2026.11 release | external reference spectra (A9) | CC0, CC BY, CC BY-SA records only; 41,908 NC records dropped | 102,635 records kept, 94,117 spectra indexed, 8,398 structures | `external_index/` (`build-external-index`) |
| PubChem (full) | | class-2 candidates beyond PubChemLite | NCBI data policy; some depositor terms | | not used |

Models trained on the competition data (`ranker-*/`, `fp_models/`) also travel in `casmi-extra`, which is why that
dataset stays private (the data licence is CC BY-NC 4.0).
