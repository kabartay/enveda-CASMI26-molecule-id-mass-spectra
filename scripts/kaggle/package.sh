#!/usr/bin/env bash
# Stage the three private Kaggle datasets the submission notebook needs, under build/kaggle/.
# casmi-extra holds external data (COCONUT cache: CC0; PubChemLite: CC BY 4.0; MassBank: CC0/BY/BY-SA records only)
# and the LightGBM ranker, which is trained on competition data: it must stay private.
# Uploading is a separate, owner-approved step:
#   kaggle datasets create -p build/kaggle/casmi-code --dir-mode zip   (first time; private by default)
#   kaggle datasets version -p build/kaggle/casmi-code --dir-mode zip -m "<git sha>"   (later)
# The wheels target Kaggle's image (Linux x86_64): RDKit for CPython 3.11 to 3.13 (the image moved to 3.13
# in 2026), and the polars version the code is tested with (abi3, so one build covers every CPython).
set -euo pipefail
cd "$(dirname "$0")/../.."
user="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
out=build/kaggle
rm -rf "$out"
mkdir -p "$out/casmi-code" "$out/casmi-wheels" "$out/casmi-extra"
git diff --quiet HEAD -- casmi || { echo "casmi/ has uncommitted changes; commit first" >&2; exit 1; }
git archive HEAD casmi | tar -x -C "$out/casmi-code"
find "$out/casmi-code" -name '__pycache__' -prune -exec rm -rf {} +
for py in 311 312 313; do
  uvx pip download --quiet --no-deps --only-binary=:all: --platform manylinux_2_28_x86_64 \
    --python-version "$py" --dest "$out/casmi-wheels" rdkit==2026.3.3
done
uvx pip download --quiet --only-binary=:all: --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 \
  --platform manylinux2014_x86_64 --python-version 313 --dest "$out/casmi-wheels" polars==2.1.0
for f in coconut.parquet pubchemlite.parquet; do cp "data/cache/$f" "$out/casmi-extra/"; done
cp -R data/cache/external_index data/cache/ranker-* "$out/casmi-extra/"
if [ -f data/cache/fp_models/fp_models/full.npz ]; then
  mkdir -p "$out/casmi-extra/fp_models" && cp data/cache/fp_models/fp_models/full.npz "$out/casmi-extra/fp_models/"
fi
if [ -f data/cache/fp_models/h2048s005-e300/e120/full.npz ]; then  # A5 2048 wide, synthetic 0.05, 120 epochs
  mkdir -p "$out/casmi-extra/fp_models" && cp data/cache/fp_models/h2048s005-e300/e120/full.npz \
    "$out/casmi-extra/fp_models/h2048s005-e120.npz"
fi
sha=$(git rev-parse --short HEAD)
for name in casmi-code casmi-wheels casmi-extra; do
  cat > "$out/$name/dataset-metadata.json" <<JSON
{"title": "$name", "id": "$user/$name", "licenses": [{"name": "other"}], "description": "Private input for the CASMI 2026 entry ($sha)"}
JSON
done
ls -la "$out"/*
