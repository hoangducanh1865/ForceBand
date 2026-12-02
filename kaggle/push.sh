#!/usr/bin/env bash
# Push a Kaggle kernel from kaggle/<name>/ as a new "Save Version" run, pinned to the current HEAD commit
# (which must already be on origin). Auth: KAGGLE_API_TOKEN in the environment (never stored here).
# Usage: KAGGLE_API_TOKEN=... bash kaggle/push.sh forceband_calib [kaggle-cli]
set -euo pipefail
name=${1:?kernel dir under kaggle/}
KAGGLE=${2:-kaggle}
cd "$(dirname "$0")/.."
head=$(git rev-parse HEAD)
git fetch -q origin
git branch -r --contains "$head" | grep -q origin/ || { echo "HEAD $head is not on origin; push first" >&2; exit 1; }
tmp=$(mktemp -d)
cp kaggle/"$name"/* "$tmp"/
sed -i.bak "s/COMMIT_PLACEHOLDER/$head/" "$tmp/run.py" && rm -f "$tmp/run.py.bak"
grep -q "$head" "$tmp/run.py"
"$KAGGLE" kernels push -p "$tmp"
echo "pushed $name at $head"
rm -rf "$tmp"
