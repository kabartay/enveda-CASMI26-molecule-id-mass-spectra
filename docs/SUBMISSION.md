# Submitting on Kaggle

The competition is a code competition: Kaggle re-runs a notebook offline on the hidden test set
(at most 9 h, CPU, output `submission.csv`). Every upload and every submission needs the owner's
approval first (5 submissions a day, 2 final picks).

## Inputs

| Input | Contents | Visibility |
|---|---|---|
| Competition data | `train.parquet`, `test.parquet` (mounted by Kaggle) | competition only |
| `casmi-code` | the `casmi` package at a committed sha | private dataset |
| `casmi-wheels` | `rdkit==2026.3.3` wheels for CPython 3.11 and 3.12, Linux x86_64 | private dataset |

Nothing derived from the competition data is uploaded: the notebook builds the structure-key cache
and the library index inside the run.

## Steps

1. Commit; the package script refuses uncommitted changes under `casmi/`.
2. Stage the inputs: `KAGGLE_USER=<username> scripts/kaggle/package.sh` (writes `build/kaggle/`).
3. With approval, upload them: `kaggle datasets create -p build/kaggle/casmi-code --dir-mode zip` the first time
   (private by default; `--dir-mode zip` uploads the package folder), then `kaggle datasets version -p build/kaggle/casmi-code --dir-mode zip -m "<sha>"`; the
   same for `casmi-wheels`.
4. Push the kernel (`notebooks/submit/kernel-metadata.json`, private, CPU, internet off):
   `kaggle kernels push -p notebooks/submit`. The kernel runs on the
   visible test, which is copied from train, so its score there means nothing; check the log for
   timings and that `check-submission` passed.
5. With approval, submit the kernel version from the competition page and record the public score in
   `docs/DESIGN.md`.

## Budget

Measured locally (2026-11-16): key cache 2,572 CPU s (about 11 min on 4 cores). Index build and
prediction times go here once measured on Kaggle.
