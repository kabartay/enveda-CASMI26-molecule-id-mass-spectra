# Architecture

Clean architecture in four layers. Dependencies point inwards only; `tests/test_architecture.py`
fails the build if a module imports an outer layer, or if `domain`/`application` import anything
beyond the standard library and numpy.

```
interfaces  ──►  adapters  ──►  application  ──►  domain
(CLI, notebook)  (RDKit, parquet,  (use cases,      (entities, pure rules)
 wiring)          CSV, indexes)     ports)
```

## Layers

### `casmi/domain`: entities and pure rules

| Module | Contents |
|---|---|
| `spectrum.py` | `Spectrum`, `MoleculeQuery` (all spectra of one `molecule_id`), `Structure`, `ReferenceSpectrum` |
| `adducts.py` | The ten test adducts; neutral mass from precursor m/z and back; ppm error |
| `peaks.py` | `CleaningConfig`, `clean_peaks` (floor, above-precursor, top-N, sqrt, L2), greedy `cosine` and modified cosine, vectorised `cosine_many` (one query against many references) |
| `candidates.py` | `Candidate`, `merge_by_key`, `top_k` (best 25 distinct keys) |
| `scoring.py` | Reciprocal rank and MRR on keys; `paired_bootstrap` |
| `folds.py` | `fold_of(key)`: stable salted hash into 5 structure-disjoint folds |

### `casmi/application`: use cases and ports

`ports.py` declares what the use cases need, as `typing.Protocol`s:

| Port | Purpose | Implemented by |
|---|---|---|
| `StructureKeyer` | SMILES to the metric's identity key | `adapters.rdkit_structures.RdkitKeyer` |
| `QuerySource` | Molecules to identify | `adapters.parquet_spectra.ParquetQuerySource` |
| `ReferenceSource` | Labelled spectra, filtered and fold-aware | `adapters.parquet_spectra.ParquetReferenceSource` |
| `CandidateGenerator` | Propose structures for a query | `adapters.library_search.LibrarySearchGenerator` |
| `CandidateRanker` | Re-score pooled candidates | `AnalogScorer`, `FingerprintScorer`, `FragmentScorer`, `TieredRanker`, `LearnedRanker`, `LeaderSafeRanker`, chained by `identify.RankerChain` |
| `SubmissionSink` | Write predictions | `adapters.submission_csv.CsvSubmission` |

Use cases:

- `identify.IdentifyMolecules`: pool candidates from every generator, optional re-rank, keep the best
  25 distinct keys, fall back to `C` so the file is always valid.
- `evaluate.build_holdout`: one query per held-out structure from reference spectra, keeping only
  test-like spectra (test adducts, base peak, optional cap on the number of structures).
- `evaluate.evaluate`: the competition rule through the `StructureKeyer` port; `Evaluation.recall`
  and `.subset` for per-class reporting.
- `evaluate.adoption_rule`: paired bootstrap CI > 0 and every fold gains.
- `identify.RankerChain`: runs rankers in order, each on the previous one's list.
- `leader.LeaderSafeRanker` (A7, not adopted): a library match above a cosine keeps rank 1.

### `casmi/adapters`: the outside world

- `rdkit_structures.py`: the metric's key (stereo stripped, tautomer canonicalised, InChIKey14), warns
  if RDKit is not 2026.03.3; `formula_and_mass`.
- `structure_cache.py`: metric key, formula and monoisotopic mass of every training SMILES, built once
  (`python -m casmi build-key-cache`) into `data/cache/structure_keys.parquet`.
- `parquet_spectra.py`: test queries; training references streamed in 50,000-row record batches. Given a
  `StructureCache`, references carry the metric key (used for folds and matching) and the mass.
- `library_index.py`: `LibraryIndex`, every usable training spectrum cleaned once and sorted by
  (ionisation mode, structure mass) so a mass window is one contiguous slice; saved to
  `data/cache/library_index/`. Validation hides spectra with masks (`mask_excluding`,
  `mask_excluding_structures`) instead of rebuilding.
- `library_search.py`: `LibrarySearchGenerator`, mass window from precursor and adduct, `cosine_many`,
  per-structure aggregation (`max`, `top3`, `spectrum_mean`), mass-only fallback below every match.
- `submission_csv.py`: write and read `submission.csv` with Kaggle's rejection rules.
- `coconut.py`: COCONUT structures keyed like the training data, cached by `build-coconut-cache`.
- `pubchemlite.py`: PubChemLite load (CSV or the slim parquet), PubMed and patent counts for the popularity prior.
- `pool_retrieval.py`: `CandidatePool` (COCONUT + PubChemLite + training structures, sorted by mass),
  `PoolRetrievalGenerator` (every pool structure in the mass window, ordered by a hand-set `PriorWeights` prior,
  best `max_candidates` kept), `TieredRanker` (library tier above pool tier before the learned ranker).
- `analogs.py`: `AnalogScorer` (A3), candidates related by Tanimoto to the query's spectral analogues.
- `fragments.py`: `FragmentScorer` (A4), share of the spectrum explained by bond-cleavage fragments.
- `external_library.py`: MassBank index with permissive licences only (A9), searched like the training library.
- `fingerprint_model.py`: spectrum-to-Morgan-bits MLP in numpy (A5) and `FingerprintScorer` (`fp_ll`).
- `learned_ranker.py`: LightGBM lambdarank over candidate features and their per-molecule gaps and ranks (A6);
  saved rankers record their features and tie rule.
- `network.py`: in-batch molecular network rerank (A10, measured, not in the submission).

### `casmi/interfaces`: composition root

`cli.py` is the only place adapters are built and wired into use cases. `CASMI_DATA` points at the data
directory (default `data/raw`) and `CASMI_CACHE` at derived caches (default `data/cache`), so the Kaggle
notebook runs the same code.

```bash
.venv/bin/python -m casmi build-key-cache --workers 6
.venv/bin/python -m casmi predict --out submissions/smoke.csv
.venv/bin/python -m casmi check-submission submissions/smoke.csv
.venv/bin/python -m casmi holdout-stats --fold 0 --library enveda-np-examples
.venv/bin/python -m casmi build-library-index
.venv/bin/python -m casmi evaluate --fold 0 --protocol class1 --name lib-max-10ppm-f0
.venv/bin/python -m casmi compare runs/lib-max-10ppm-f0.json runs/lib-top3-10ppm-f0.json
.venv/bin/python -m casmi build-coconut-cache          # COCONUT metric keys (hours)
.venv/bin/python -m casmi build-external-index         # MassBank (A9)
.venv/bin/python -m casmi evaluate ... --dump-features runs/dump-X.parquet   # candidate features for A6
.venv/bin/python -m casmi train-ranker --dump runs/dump-X.parquet --run runs/X.json --save data/cache/ranker-X
.venv/bin/python -m casmi train-fingerprint --out data/cache/fp_models/X --epochs 60
```

`notebooks/submit/submit.py` is the Kaggle script kernel: it installs the RDKit wheel, builds both
caches from `train.parquet` inside the run, and calls `predict`. `scripts/kaggle/package.sh` stages its
three private input datasets in `build/kaggle/`.

## Where new code goes

| You are adding | Put it in | Then |
|---|---|---|
| A rule with no I/O (new similarity, aggregation, fold scheme) | `domain/` | unit test in `tests/domain/` |
| A new source of candidates (library search, PubChem, embeddings) | `adapters/` implementing `CandidateGenerator` | wire in `interfaces/cli.py` |
| A learned ranker | `adapters/` implementing `CandidateRanker`; features computed from domain functions | |
| A new data file or external database | `adapters/` behind an existing or new port | licence and source in `docs/DATA.md` |
| A one-off analysis | `scripts/experiments/` | result in `docs/DESIGN.md` |

A change that adds or alters a port updates this file.

## Tests

`.venv/bin/python -m pytest` runs everything. Tests marked `data` need `data/raw/` and skip without it.
Fakes for ports live in the test files (see `tests/application/test_identify_evaluate.py`).

## Known costs

- Streaming all of `train.parquet` for one library peaks at 4.8 GB RSS (MEASURED 2026-11-16), because every
  row group is decoded. Per-library cache files are the planned fix.
- `cosine` is pure Python over matched pairs: fine for thousands of comparisons, not for millions.
  Library search uses `cosine_many` instead.
