# Design log

## 1. Problem

Rank up to 25 candidate structures per test molecule from its 1-9 timsTOF MS/MS spectra
(visible copy: median 3). MRR@25 on stereo-stripped, tautomer-canonical InChIKey14.

The organisers split test molecules into three hidden classes:

1. structure has public reference spectra (library search can find it);
2. structure is in PubChem or COCONUT but has no public spectra (database retrieval plus re-ranking);
3. structure is not in PubChem (de novo; treated as out of scope at first).

Leaderboard on 2026-11-16 (from the owner's notes): 1st 0.549, 10th 0.507, 100th 0.492,
median 0.433; best public notebooks 0.482-0.489. Public LB fraction unknown.

## 2. Data first look (2026-11-16, `scripts/inspect_data.py`, output in `docs/data_first_look.txt`)

- train: 2,539,608 spectra, 275,810 unique InChIKey14, 21 parquet row groups, 121 adduct strings.
  Metadata columns alone take ~175 MB in polars; the peak arrays are the bulk of the 3 GB.
- Positive mode 1,899,640, negative 639,968 spectra.
- `enveda-np-examples`: 1,184 spectra, 250 structures (the data page says 1,151). All 250 structures
  also appear in other libraries, so it measures how well cross-library search transfers to timsTOF.
- `precursor_error_ppm`: |ppm| median 1.5, 90th percentile 5.0, 99th percentile 2,884, so a
  small share of labels or adducts are wrong; filter before using a spectrum as a reference.
- Visible test: 1,213 spectra, 400 molecules, 1-9 spectra each. Adducts: [M+H]+ 959, [M-H]- 193,
  [M+CH2O2-H]- 31, [M+Na]+ 22, [M+NH4]+ 4, [M+Cl]- 2, [M+K]+ 2.
- Visible test rows are copied from train, so they carry no information about the hidden set.

## 3. Metric notes

- The answer key may list several accepted structures per molecule (comma separated).
- Only the first matching guess counts: deduplicate candidates by InChIKey14 before filling 25 slots
  (`casmi.metric.dedupe`).
- An unparseable guess is just a miss; a missing molecule scores 0.

## 4. Plan

1. Validation set: structure-disjoint folds on train, with an extra split built to look like the
   hidden test (timsTOF spectra, natural-product-like molecules, the ten test adducts), and the
   class 1/2 mix controlled by whether a structure's spectra are kept in the reference library.
2. Baseline: spectral library search (cosine / modified cosine over cleaned peaks) aggregated
   per molecule; score it locally and on the LB.
3. Candidate retrieval for class 2: formula/mass index over PubChem and COCONUT, packaged as a
   public Kaggle dataset (size and licence to check).
4. Re-ranker: gradient-boosted model over candidate features (spectral similarity, formula fit,
   fragment explanation, prior such as PubChem citation counts or NP-likeness).

## 5. Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-16 | Local metric copied from the official notebook, RDKit pinned to 2026.3.3 | Canonical tautomers differ between RDKit releases |

## 6. Results

None yet.

## 7. Ideas not yet tried

- Pre-trained spectrum embeddings (DreaMS) for library search and as re-ranker features.
- Formula annotation (SIRIUS / MIST-CF style) to narrow class 2 retrieval.
- Fragment-tree or in-silico fragmentation scores for candidates without reference spectra.
