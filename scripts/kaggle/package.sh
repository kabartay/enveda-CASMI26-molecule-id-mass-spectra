#!/usr/bin/env bash
# Stage the two private Kaggle datasets the submission notebook needs, under build/kaggle/.
# Uploading is a separate, owner-approved step:
#   kaggle datasets create -p build/kaggle/casmi-code --dir-mode zip   (first time; private by default)
#   kaggle datasets version -p build/kaggle/casmi-code --dir-mode zip -m "<git sha>"   (later)
# The wheel targets Kaggle's image (Linux x86_64); both CPython 3.11 and 3.12 wheels are staged.
set -euo pipefail
cd "$(dirname "$0")/../.."
user="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
out=build/kaggle
rm -rf "$out"
mkdir -p "$out/casmi-code" "$out/casmi-wheels"
git diff --quiet HEAD -- casmi || { echo "casmi/ has uncommitted changes; commit first" >&2; exit 1; }
git archive HEAD casmi | tar -x -C "$out/casmi-code"
find "$out/casmi-code" -name '__pycache__' -prune -exec rm -rf {} +
for py in 311 312; do
  uvx pip download --quiet --no-deps --only-binary=:all: --platform manylinux_2_28_x86_64 \
    --python-version "$py" --dest "$out/casmi-wheels" rdkit==2026.3.3
done
sha=$(git rev-parse --short HEAD)
for name in casmi-code casmi-wheels; do
  cat > "$out/$name/dataset-metadata.json" <<JSON
{"title": "$name", "id": "$user/$name", "licenses": [{"name": "other"}], "description": "Private input for the CASMI 2026 entry ($sha)"}
JSON
done
ls -la "$out"/*
