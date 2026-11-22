#!/usr/bin/env bash
# Stage the three PUBLIC datasets the public notebook attaches, under build/kaggle-public/ (publish-public-notebook).
#   casmi-public-code   the casmi package at a committed sha, and wheels for RDKit 2026.3.3 (the metric's version,
#                       BSD-3) and polars 2.1.0 (the tested version, MIT)                                   (MIT)
#   casmi-public-extra  external caches: COCONUT keys (CC0), slim PubChemLite (CC BY 4.0), MassBank index of
#                       CC0 / CC BY / CC BY-SA records                                                   (CC BY-SA 4.0)
#   casmi-public-models the ranker and fingerprint model the notebook uses, trained locally on the competition
#                       data                                                                             (CC BY-NC 4.0)
# Never staged: raw competition data, or any cache built from it (structure keys, library index); the notebook
# builds those in its run. Uploading and making public are separate, owner-approved steps.
# Usage: KAGGLE_USER=<user> [RANKER=ranker-noprior-fp2] [FP_MODEL=fp_models/h2048s005-e300/e120/full.npz] \
#   scripts/kaggle/package_public.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
user="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
ranker="${RANKER:-ranker-noprior-fp2}"
fp_model="${FP_MODEL:-fp_models/h2048s005-e300/e120/full.npz}"
out=build/kaggle-public
rm -rf "$out"
mkdir -p "$out/casmi-public-code" "$out/casmi-public-extra" "$out/casmi-public-models"
git diff --quiet HEAD -- casmi || { echo "casmi/ has uncommitted changes; commit first" >&2; exit 1; }
sha=$(git rev-parse --short HEAD)

# Code: the package and its licence; RDKit because Kaggle's image has none, polars 2.1.0 because it ships 1.x.
git archive HEAD casmi LICENSE | tar -x -C "$out/casmi-public-code"
find "$out/casmi-public-code" -name '__pycache__' -prune -exec rm -rf {} +
uvx pip download --quiet --only-binary=:all: --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 \
  --platform manylinux2014_x86_64 --python-version 313 --dest "$out/casmi-public-code/wheels" polars==2.1.0
for py in 311 312 313; do
  uvx pip download --quiet --no-deps --only-binary=:all: --platform manylinux_2_28_x86_64 --python-version "$py" \
    --dest "$out/casmi-public-code/wheels" rdkit==2026.3.3
done

# External caches: no competition data in any of them.
cp data/cache/coconut.parquet data/cache/pubchemlite.parquet "$out/casmi-public-extra/"
cp -R data/cache/external_index "$out/casmi-public-extra/"
cat > "$out/casmi-public-extra/ATTRIBUTION.md" <<'EOF'
# Sources and licences

- `coconut.parquet`: metric keys, formula and mass of the COCONUT natural products database (November 2026
  release, CC0 1.0). Sorokina et al., J. Cheminform. 13, 2 (2021); Chandrasekhar et al., Nucleic Acids Res. (2025).
- `pubchemlite.parquet`: a slim copy of PubChemLite for Exposomics (release 2026-09-25 on Zenodo, CC BY 4.0).
  Schymanski et al., J. Cheminform. 13, 19 (2021). Columns kept: key, SMILES, mass, PubMed and patent counts,
  annotation types.
- `external_index/`: cleaned MS/MS spectra of MassBank release 2026.11, only records licensed CC0, CC BY or
  CC BY-SA (non-commercial records dropped). MassBank consortium, https://massbank.eu. Each record keeps its own
  licence; the dataset as a whole is CC BY-SA 4.0 because of the CC BY-SA records.

None of these files contains data from the Enveda CASMI 2026 competition.
EOF

# Models: trained locally on the competition data (CC BY-NC 4.0), so the same terms apply.
cp -R "data/cache/$ranker" "$out/casmi-public-models/ranker"
mkdir -p "$out/casmi-public-models/fp_model"
cp "data/cache/$fp_model" "$out/casmi-public-models/fp_model/full.npz"
cat > "$out/casmi-public-models/LICENSE.md" <<EOF
# Licence

These models were trained on the Enveda CASMI 2026 competition data (CC BY-NC 4.0, Enveda). They are shared
under the same terms: CC BY-NC 4.0, non-commercial use, with attribution to Enveda and the CASMI 2026
competition. Code that loads them: casmi-public-code (MIT), commit $sha.

- ranker/: LightGBM lambdarank models (4 seeds) and their feature list and tie rule ($ranker).
- fp_model/full.npz: spectrum-to-Morgan-fingerprint MLP, 2048 x 2048 hidden, 120 epochs ($fp_model).
EOF

meta() {  # name licence description
  cat > "$out/$1/dataset-metadata.json" <<EOF
{"title": "$1", "id": "$user/$1", "licenses": [{"name": "$2"}], "description": "$3 Built from commit $sha."}
EOF
}
meta casmi-public-code other "The casmi package (MIT licence, see LICENSE) for the Enveda CASMI 2026 public notebook, with RDKit 2026.3.3 (BSD-3) and polars 2.1.0 (MIT) wheels."
meta casmi-public-extra CC-BY-SA-4.0 "External caches for the casmi public notebook: COCONUT keys, slim PubChemLite, MassBank index. See ATTRIBUTION.md."
meta casmi-public-models CC-BY-NC-4.0 "Ranker and fingerprint model for the casmi public notebook, trained on the CASMI 2026 data (CC BY-NC 4.0). See LICENSE.md."
.venv/bin/python scripts/kaggle/build_public_notebook.py "$user" "$out/notebook"
find "$out" -maxdepth 2 | sort
du -sh "$out"/*
