# Submitting on Kaggle

The competition is a code competition: Kaggle re-runs a notebook offline on the hidden test set
(at most 9 h, CPU, output `submission.csv`). Every upload and every submission needs the owner's
approval first (5 submissions a day, 2 final picks).

## Inputs

| Input | Contents | Visibility |
|---|---|---|
| Competition data | `train.parquet`, `test.parquet` (mounted by Kaggle) | competition only |
| `casmi-code` | the `casmi` package at a committed sha | private dataset |
| `casmi-wheels` | `rdkit==2026.3.3` wheels for CPython 3.11 to 3.13 and `polars==2.1.0` (abi3), Linux x86_64 | private dataset |
| `casmi-extra` | `coconut.parquet` (COCONUT metric-key cache, CC0), `pubchemlite.parquet` (slim PubChemLite, CC BY 4.0), `external_index/` (MassBank CC0/BY/BY-SA records), `ranker-*/` (LightGBM rankers trained on competition data), `fp_models/full.npz` (A5 model, likewise) | private dataset; never public (the ranker derives from competition data) |

The Kaggle image runs Python 3.13 (found 2026-11-16, when the first dry run failed on a missing cp313
wheel). The notebook prints the Python version and imports every dependency before the long build, so a
missing package fails in seconds.

Nothing derived from the competition data is uploaded: the notebook builds the structure-key cache
and the library index inside the run.

## Steps

1. Commit; the package script refuses uncommitted changes under `casmi/`.
2. Stage the inputs: `KAGGLE_USER=<username> scripts/kaggle/package.sh` (writes `build/kaggle/`).
3. With approval, upload them: `kaggle datasets create -p build/kaggle/casmi-code --dir-mode zip` the first time
   (private by default; `--dir-mode zip` uploads the package folder), then `kaggle datasets version -p build/kaggle/casmi-code --dir-mode zip -m "<sha>"`; the
   same for `casmi-wheels` and `casmi-extra`.
4. Push the kernel (`notebooks/submit/kernel-metadata.json`, private, CPU, internet off):
   `kaggle kernels push -p notebooks/submit`. The kernel runs on the
   visible test, which is copied from train, so its score there means nothing; check the log for
   timings and that `check-submission` passed.
5. With approval, submit the kernel version from the competition page and record the public score in
   `docs/DESIGN.md`.

## Budget

Measured on Kaggle (2026-11-17, kernel version 3, adopted pipeline, 4 CPUs, Python 3.13, lightgbm 4.6.0, visible
test of 400 molecules): `build-key-cache` 2,039 s, `build-library-index` 254 s, `predict` with pool, A2-A4, A8, A9 and
the A6 ranker 3,343 s, `check-submission` 5 s; about 95 min of the 9 h limit. The output matched the local run
(lightgbm 4.7.0) row for row.

Measured on Kaggle (2026-11-16, kernel version 2, 4 CPUs, Python 3.13, visible test of 400 molecules):

| Step | Wall time |
|---|---|
| install wheels and check imports | under 1 min |
| `build-key-cache --workers 4` | 2,012 s (33.5 min) |
| `build-library-index` | 251 s (peak RSS 2.6 GB) |
| `predict` | 4 s |
| `check-submission` | 1 s |
| total | about 38 min of the 9 h limit |

The key cache dominates. The hidden test has about the same size (~400 molecules), so prediction time
should stay small; the 9 h limit leaves room for slower candidate generators and a re-ranker. The image
ships polars 1.35.2, which the notebook replaces with the tested 2.1.0.
