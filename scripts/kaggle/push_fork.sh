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
if [ -f "$out_dir/submission.csv" ]; then
  rows=$(($(wc -l < "$out_dir/submission.csv") - 1))
else  # the output listing can hit HTTP 429 (the kernel writes hundreds of files): read the row count from the run log
  for _ in 1 2 3 4 5; do  # the log download can come back empty (rate limit): retry before reading it as 0 rows
    kaggle kernels logs "$kernel" > "$out_dir/run.log" 2>/dev/null || true
    grep -q -E "SUBMISSION READY|'rows': [0-9]+" "$out_dir/run.log" && break
    sleep 60
  done
  # e160 prints "SUBMISSION READY ... rows N"; the s531 lineage ends with a final check "'rows': N"
  rows=$(grep -o -E "SUBMISSION READY: /kaggle/working/submission.csv rows [0-9]+|'rows': [0-9]+" "$out_dir/run.log" \
    | tail -1 | grep -o -E '[0-9]+$' || echo 0)
fi
[ "$rows" -eq 400 ] || { echo "submission.csv has $rows rows, expected 400" >&2; exit 1; }
if [ -n "${SUBMIT_NOT_BEFORE:-}" ]; then  # e.g. "2026-12-13 00:05" (UTC): wait for the next day's submission quota
  nb=$(date -j -u -f "%Y-%m-%d %H:%M" "$SUBMIT_NOT_BEFORE" +%s)
  while [ "$(date -u +%s)" -lt "$nb" ]; do sleep 300; done
fi
kaggle competitions submit -c "$COMP" -k "$kernel" -v "$version" -f submission.csv -m "$message (v$version)" 2>&1 \
  | grep -v outdated
echo "$(date +%H:%M) submitted $kernel v$version"
