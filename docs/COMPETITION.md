# Competition facts

Source: the competition pages, fetched 2026-11-16 with
`kaggle competitions pages list --content enveda-CASMI26-molecule-id-mass-spectra` into `refs/pages/`
(not in git). Re-fetch if in doubt; organisers may update them.

## Task and metric

- For each test molecule, up to 25 SMILES, best first, joined by `;` in one field: `molecule_id,smiles`.
- MRR@25: 1/rank of the first correct guess, else 0, averaged over molecules.
- Correct = same tautomer-canonical InChIKey14 after removing stereochemistry, RDKit pinned at 2026.03.3
  (official notebook `metric/casmi-mean-reciprocal-rank`, copy in `refs/metric/`). An answer may list
  several accepted structures.
- Rejected: missing column, empty file, nulls, repeated `molecule_id`, more than 25 guesses. An
  unparseable guess is just a miss.
- Public/private leaderboard split: not stated on the pages.

## Test set

~1,500 spectra of ~400 molecules, 1-16 spectra each (median 3), all Bruker timsTOF; monoisotopic mass
157-1,159 Da (median 348). Ten adducts: `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`,
`[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`.

Three hidden novelty classes; their mix is not disclosed:

1. structure has public reference MS/MS spectra;
2. structure in PubChem or COCONUT without public spectra;
3. structure not in PubChem (de novo).

The visible `test.parquet` holds training examples and is replaced by the hidden set at scoring.

## Code requirements

- Submit through a notebook: CPU or GPU, at most 9 h run time, internet off, output `submission.csv`.
- Free, public external data and pre-trained models are allowed ("reasonably accessible to all",
  "minimal cost").

## Timeline (23:59 UTC)

| Date | Event |
|---|---|
| 2026-09-14 | Start |
| 2026-12-07 | Entry and team-merger deadline |
| 2026-12-14 | Final submission deadline |

## Limits and licences

- 5 submissions a day; 2 final submissions selected for judging; teams of up to 5.
- Competition data: CC BY-NC 4.0, competition and non-commercial research use only; do not
  redistribute it to anyone not in the competition.
- Winners license their submission and code under MIT and must deliver training and inference code with
  a reproducible description.
- Prizes: USD 16,000 / 12,000 / 9,000 / 7,000 / 6,000 for places 1-5.
