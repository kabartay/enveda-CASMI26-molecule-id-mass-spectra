#!/usr/bin/env bash
# Push the submission kernel with one finishing variant and submit it (owner-approved variants only).
# Usage: scripts/kaggle/push_variant.sh 'tail15:tail=0.15' [TIER_TOP_N]
#        RANKER=ranker-fptier TIER_FP_TOP_N=100 RANK_DEPTH=300 scripts/kaggle/push_variant.sh '' 100
#        (the environment overrides the notebook's RANKER, TIER_FP_TOP_N and RANK_DEPTH when set)
# Sets VARIANT (and TIER_TOP_N) in notebooks/submit/submit.py, commits, pushes (retrying every 10 min while Kaggle's
# CPU sessions are full), waits for the fast commit run, checks that it recognised the visible test, then submits
# that kernel version. The public score arrives later: `kaggle competitions submissions -c "$COMP"`.
set -euo pipefail
cd "$(dirname "$0")/../.."
variant="${1?variant spec, e.g. tail15:tail=0.15 (empty: the pipeline list)}"
tier="${2:-0}"
COMP=enveda-CASMI26-molecule-id-mass-spectra
KERNEL=muhakabartay/casmi26-submit
sed -i '' "s|^VARIANT = .*|VARIANT = \"$variant\"|; s|^TIER_TOP_N = [0-9]*|TIER_TOP_N = $tier|" notebooks/submit/submit.py
[ -n "${RANKER:-}" ] && sed -i '' "s|^RANKER = \"[^\"]*\"|RANKER = \"$RANKER\"|" notebooks/submit/submit.py
[ -n "${TIER_FP_TOP_N:-}" ] && sed -i '' "s|^TIER_FP_TOP_N = [0-9]*|TIER_FP_TOP_N = $TIER_FP_TOP_N|" notebooks/submit/submit.py
[ -n "${RANK_DEPTH:-}" ] && sed -i '' "s|^RANK_DEPTH = .*|RANK_DEPTH = $RANK_DEPTH|" notebooks/submit/submit.py
git add notebooks/submit/submit.py
git diff --cached --quiet || git -c user.email=mukharbek.organokov@gmail.com commit -q \
  -m "submit: variant ${variant%%:*}, tier $tier, fp ${TIER_FP_TOP_N:-0}, depth ${RANK_DEPTH:-default}, ${RANKER:-ranker}"
sha=$(git rev-parse --short HEAD)
while kaggle kernels status "$KERNEL" 2>/dev/null | grep -q -E "QUEUED|RUNNING"; do sleep 30; done  # never cancel a run
for i in $(seq 1 144); do
  out=$(kaggle kernels push -p notebooks/submit 2>&1 | grep -v outdated || true)
  echo "$(date +%H:%M) push try $i: $out"
  case "$out" in *"Maximum batch"*) sleep 600 ;; *successfully*) break ;; *) exit 1 ;; esac
done
version=$(echo "$out" | sed -n 's/.*Kernel version \([0-9]*\) successfully.*/\1/p')
[ -n "$version" ] || { echo "no version in push output" >&2; exit 1; }
# The status still shows the previous version's COMPLETE for a while after a push: wait for the new run to show up,
# then for it to finish (a push during a running commit would cancel it).
for _ in $(seq 1 20); do kaggle kernels status "$KERNEL" 2>/dev/null | grep -q -E "QUEUED|RUNNING" && break; sleep 15; done
until kaggle kernels status "$KERNEL" 2>/dev/null | grep -q -E "COMPLETE|ERROR|CANCEL"; do sleep 30; done
kaggle kernels status "$KERNEL" 2>/dev/null | grep -q COMPLETE || { echo "commit run of v$version failed" >&2; exit 1; }
log=$(mktemp -d)
kaggle kernels output "$KERNEL" -p "$log" >/dev/null 2>&1
grep -q "visible test: commit run" "$log"/*.log || { echo "v$version: fast commit line missing" >&2; exit 1; }
kaggle competitions submit -c "$COMP" -k "$KERNEL" -v "$version" -f submission.csv \
  -m "${variant%%:*} (tier $tier, fp ${TIER_FP_TOP_N:-0}, depth ${RANK_DEPTH:-default}, ${RANKER:-}) $variant ($sha)" \
  2>&1 | grep -v outdated
echo "$(date +%H:%M) submitted v$version: $variant, tier $tier"
