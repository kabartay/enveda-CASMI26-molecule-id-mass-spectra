#!/usr/bin/env bash
# Push a staged public-notebook fork (owner-approved, run on Kaggle only, never locally) and submit it.
#
#     scripts/kaggle/push_fork.sh DIR KERNEL MESSAGE
#
# DIR holds the notebook and its kernel-metadata.json (staged under the ignored build/). Pushes once (TRIES=n retries
# every 10 min while Kaggle's batch sessions are full; only with the owner's go), waits for the commit run, checks that submission.csv has one row per
# visible-test molecule, then submits that version with MESSAGE.
set -euo pipefail
dir=$1 kernel=$2 message=$3
COMP=enveda-CASMI26-molecule-id-mass-spectra
# GPU slots are shared with other projects and the owner gives the go per run: one push attempt unless TRIES is set.
for try in $(seq 1 "${TRIES:-1}"); do
  [ "$try" -gt 1 ] && sleep 600
  out=$(kaggle kernels push -p "$dir" 2>&1 | grep -v outdated || true)
  echo "$(date +%H:%M) push try $try: $out"
  version=$(echo "$out" | sed -n 's/.*version \([0-9]*\) successfully pushed.*/\1/p')
  [ -n "$version" ] && break
  echo "$out" | grep -q "session count" || exit 1
done
[ -n "${version:-}" ] || { echo "no free session" >&2; exit 1; }
for _ in $(seq 1 20); do kaggle kernels status "$kernel" 2>/dev/null | grep -q -E "QUEUED|RUNNING" && break; sleep 15; done
until kaggle kernels status "$kernel" 2>/dev/null | grep -q -E "COMPLETE|ERROR|CANCEL"; do sleep 60; done
kaggle kernels status "$kernel" 2>/dev/null | grep -q COMPLETE || { echo "commit run of v$version failed" >&2; exit 1; }
out_dir=runs/fork-output/$(basename "$kernel")-v$version
mkdir -p "$out_dir"
kaggle kernels output "$kernel" -p "$out_dir" --file-pattern '^submission\.csv$' >/dev/null 2>&1 || true
rows=$(($(wc -l < "$out_dir/submission.csv") - 1))
[ "$rows" -eq 400 ] || { echo "submission.csv has $rows rows, expected 400" >&2; exit 1; }
kaggle competitions submit -c "$COMP" -k "$kernel" -v "$version" -f submission.csv -m "$message (v$version)" 2>&1 \
  | grep -v outdated
echo "$(date +%H:%M) submitted $kernel v$version"
