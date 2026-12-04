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
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | PubChem tier arrays (105,875,489 structures, 150-1,250 Da: mass, SMILES offsets, ln(1+SIDs), ln(1+PMIDs), NP bits, InChIKey14), read as numpy arrays with `allow_pickle=False`; used only when `TIER_TOP_N` > 0 | public third-party dataset, licence "other" (source licences: non-commercial, with attribution; first copied from ahmedberatozer/casmi26-pubchem-tier) |

The Kaggle image runs Python 3.13 (found 2026-11-16, when the first dry run failed on a missing cp313
wheel). The notebook prints the Python version and imports every dependency before the long build, so a
missing package fails in seconds.

Nothing derived from the competition data is uploaded: the notebook builds the structure-key cache
and the library index inside the run.

## Notebook settings

The constants at the top of `notebooks/submit/submit.py` choose the pipeline; the ranker must be the one trained
on dumps made with the same pool settings.

| Constant | Meaning | v5 (0.290) | v8 and later (current, 0.289-0.291) | v6 / v7 |
|---|---|---|---|---|
| `RANKER` | directory of `casmi-extra` holding the LightGBM ranker | `ranker-noprior-fp` | `ranker-noprior-fp2` | `ranker-c300` / `ranker-c300np` |
| `FP_MODEL` | A5 model adding `fp_ll` (weight 0) | `fp_models/full.npz` | `fp_models/h2048s005-e120.npz` | `None` |
| `POOL_PRIOR` | pool prior flags and list length | `--popularity-weight 0.1` (100 kept) | same | prior without fame, `--pool-max 300` |

Every submission and its public score is a row in `docs/DESIGN.md` (results table).

Since 2026-11-25 (`add-finishing-variants`):

| Constant | Meaning |
|---|---|
| `VARIANT` | finishing variant written as `submission.csv` (`casmi.application.finishing`): `""` keeps the pipeline's list; `lead80:tau=0.8` pins a library match with cosine >= 0.8 at rank 1; `tail15:tail=0.15` adds 0.15 x popularity on ranks 2-25 (`:feat=tier_popularity` with the tier); `net35:lam=0.35` the in-test network; `e180:e180=1` demotes enveda-180-only structures |
| `TIER_TOP_N` | PubChem tier candidates per molecule (0 = off); needs `dmitriigluzdov/casmi26-pubchem-popularity-prior` attached |
| `TIER_FP_TOP_N` | with the tier, also the fingerprint model's best tier rows outside the documentation shortlist (0 = off; needs `FP_MODEL`); `add-fp-tier` |
| `RANK_DEPTH` | candidates per molecule that reach the ranker and get fragment / fingerprint scores (`None`: 200 / 100 / 200, as the shipped rankers were trained); must match the ranker: `ranker-fptier` was trained at 300 |
| `FAST_COMMIT` | the commit run recognises the visible test by the hash of its sorted molecule ids and writes the sample submission in seconds; Kaggle's scoring rerun on the hidden test runs the whole pipeline |

Kaggle scores only `submission.csv`, so each variant is its own kernel version and its own submission. Locally,
`predict --variant SPEC` (repeatable) writes `submission_<name>.csv` beside the main file from the same lists.
With `FAST_COMMIT`, the commit log proves only that the notebook starts; check new code paths with a local run first.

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
