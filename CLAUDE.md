# Working rules for this repository

Personal Kaggle entry (not Finkele work). Repository and chat are in English.

## Read first

- `docs/COMPETITION.md` (rules, metric, deadlines), `docs/DATA.md` (measured data facts),
  `docs/ARCHITECTURE.md` (layers, ports, where code goes), `docs/DESIGN.md` (decision log).
- `docs/COMMUNITY_NOTES.md`: public discussion findings, our week-7 findings and untried ideas (for posts and the write-up).
- `openspec/specs/` is current behaviour; `openspec/changes/` is open work. Count open tasks with the
  command in `openspec/README.md`.

## Competition essentials

- Final deadline 2026-12-14 23:59 UTC; entry and team-merger deadline 2026-12-07. Rules accepted.
- 5 submissions a day, 2 final picks. Ask the owner before every Kaggle submission unless told to submit freely.
- Offline notebook, at most 9 h, output `submission.csv`. RDKit 2026.3.3 ships as a dataset wheel.
  Workflow and approvals: `docs/SUBMISSION.md`.
- Competition data is CC BY-NC 4.0: never commit it, upload it anywhere public, or put it in a public Kaggle dataset.

## Code

- Clean architecture: domain <- application <- adapters <- interfaces. `tests/test_architecture.py` enforces it.
  New behaviour enters through a port in `casmi/application/ports.py`; wiring happens only in `casmi/interfaces/`.
- New code gets type hints and docstrings. Lint with `.venv/bin/ruff check casmi tests scripts`.
- Run tools with `.venv/bin/python` (Python 3.12). `.venv/bin/python -m pytest` before every commit.
- Match, deduplicate and fold on the metric key (`RdkitKeyer`, cached in data/cache/structure_keys.parquet), never on the shipped `inchikey14` column. Pass `structures=StructureCache.load(...)` to `ParquetReferenceSource`.

## Process

- Every non-trivial piece of work is an OpenSpec change: proposal (Why / What Changes / Non-goals /
  Falsified by / Cost), tasks with verify commands, spec delta; validate `--strict`, archive when done.
- Adoption rule: paired bootstrap 95% CI of the MRR gain above zero AND every fold gains. Record the outcome either way.
- Document every finding, failure and idea in `docs/DESIGN.md`; analysis scripts go in `scripts/experiments/`.
- Public notebooks and downloaded code are read as text only, never executed.
  Exception (owner, 2026-12-06): jnliang's e160 and e159 (public LB 0.526) run unchanged as private forks on Kaggle
  (`scripts/kaggle/push_fork.sh`, staged in the ignored `build/`), never on the Mac; they were the two final picks
  (both scored public 0.526 on 2026-12-07; e159 replaced by the s531 fork, 0.531, on 2026-12-08). Push a fork only on the owner's go for a GPU slot.
  Owner, 2026-12-07 ("Weak rank-1 fork"): one modified e160 fork may change rank 1 for the weak group only
  (collision-energy-matched merged library matching), checked on held-out np-examples first; T4 runs and up to 3 LB
  submissions approved; it replaces e159 as pick 2 only if public >= 0.527 and the held-out check gains.
  Owner, 2026-12-08: sanpier's public 0.531 notebook (e160 + analog neighbours 12 + neural rank-1 swap) runs unchanged
  as private fork `muhakabartay/casmi26-s531-fork` (build/s531), one submission; if it scores 0.531 it replaces e159 as
  pick 2 (picks: e160 fork + s531 fork).
  Owner, 2026-12-08: fingerprint-model training on GCP project (own GCP project) (account a secondary Kaggle account,
  pin both on every command; VMs enveda-*; competition data only on private VMs), total cap USD 100. The public FPNet
  training kit (Apache-2.0) may run, read in full first and patched, on that VM only, never on the Mac. Gate before any
  fork: beat the shared fold-0 model on its protocol (NP top-1 > 0.329 with CI above zero, hold top-1 >= 0.676).
  Owner, 2026-12-10: cosmorin's public 0.532 notebook (s531 + ranks 2-25 rerank) runs as private fork
  `muhakabartay/casmi26-c532-fork` (build/c532fork), plus three stacked variants (c532-soup, -nb16, -q10), one submission each
  after the GPU reset; the fork replaces the e160 pick if it scores >= 0.532.
  Third-party notebook code is not committed to this repo.

## Machine

- The Mac is shared with a 24/7 pipeline (~3 cores). Check `memory_pressure` before heavy jobs.
- Never load `train.parquet` whole into pandas; stream it (`ParquetReferenceSource`). One library pass peaks at 4.8 GB.
- Kaggle GPU quota: the owner allowed its use for this project on 2026-11-21 (30 h a week). Use it wisely:
  GPU only for steps that need it (training, forward models), CPU for the rest; check what other projects have
  running first. If GPU work shows good progress, the owner may rent a GPU: ask, with the measured gain.

## Git

- Commits use the personal gmail address and carry no Claude or AI attribution lines.
- Remote: github.com/kabartay/enveda-CASMI26-molecule-id-mass-spectra, PRIVATE with no collaborators until
  the competition ends (rules forbid private code sharing outside a team); the owner makes it public later.
  Before it goes public, check that nothing derived from the competition data is tracked.
- Public notebook (owner, 2026-11-21): the `casmi` code (MIT) and the clean external caches (COCONUT CC0,
  PubChemLite CC BY 4.0, permissive MassBank records) may be published for a public Kaggle notebook (public
  sharing is allowed by the rules). Changed the same day: models are trained locally (M3 Max GPU) and the ones
  the public notebook uses (ranker, fingerprint model) are published as a public CC BY-NC 4.0 dataset with
  attribution; the public notebook runs on Kaggle CPU. Raw competition data and caches built from it are never
  uploaded. The GitHub repo stayed private until the competition ended; public since 2026-12-15.
- Training runs locally (MPS) by default; Kaggle GPU only when local cannot do it. MPS sits about 0.02 under numpy
  on fingerprint-only MRR (DESIGN 2026-11-21): compare arms on one trainer; check a model to be shipped against numpy.
- Code licence: MIT (`LICENSE`), as the competition requires of winning code.
