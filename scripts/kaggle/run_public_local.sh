#!/usr/bin/env bash
# Run the public notebook's source locally against the staged public datasets (publish-public-notebook 2.1).
# Lays out build/public-run/input like /kaggle/input: the competition data (data/raw) and the three datasets staged
# by package_public.sh, as links. Writes build/public-run/working/submission.csv and the log runs/public-local.log.
# Usage: [CASMI_WORKERS=6] scripts/kaggle/run_public_local.sh   (check memory_pressure first)
set -euo pipefail
cd "$(dirname "$0")/../.."
for d in casmi-public-code casmi-public-extra casmi-public-models; do
  [ -d "build/kaggle-public/$d" ] || { echo "build/kaggle-public/$d missing: run package_public.sh" >&2; exit 1; }
done
root=build/public-run
rm -rf "$root"
mkdir -p "$root/input" "$root/working"
ln -s "$PWD/data/raw" "$root/input/enveda-casmi26-molecule-id-mass-spectra"
for d in casmi-public-code casmi-public-extra casmi-public-models; do ln -s "$PWD/build/kaggle-public/$d" "$root/input/$d"; done
CASMI_PUBLIC_INPUT="$PWD/$root/input" CASMI_PUBLIC_WORK="$PWD/$root/working" CASMI_WORKERS="${CASMI_WORKERS:-6}" \
  .venv/bin/python -u notebooks/public/casmi_public.py 2>&1 | tee runs/public-local.log
