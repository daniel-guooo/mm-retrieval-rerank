#!/usr/bin/env bash
# Prepare a fresh cloud container (or any Linux machine) for V3 work.
# Usage: source scripts/v3/setup_env.sh        (exports MMRR_* for the current shell)
set -euo pipefail
SHARED="${MMRR_SHARED_ROOT:-/mnt/project-files/v3}"
WORK="${MMRR_WORK:-$HOME/mmrr}"
if [ ! -d "$SHARED/data" ]; then
  echo "Shared bundle not found at $SHARED (set MMRR_SHARED_ROOT)" >&2; return 1 2>/dev/null || exit 1
fi
mkdir -p "$WORK"
if [ ! -f "$WORK/.bundle_ok" ]; then
  (cd "$SHARED" && sha256sum -c SHA256SUMS --quiet)
  cp -r "$SHARED/data" "$WORK/data"
  mkdir -p "$WORK/outputs/emb"
  cp -r "$SHARED/seed_outputs/emb/clip-vit-b32" "$WORK/outputs/emb/"
  touch "$WORK/.bundle_ok"
fi
export MMRR_SHARED_ROOT="$SHARED"
export MMRR_DATA_ROOT="$WORK/data"
export MMRR_OUTPUT_ROOT="$WORK/outputs"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python3 -m pip install -q -e "$REPO[v3,ranker]" 2>&1 | grep -v -i "warning" || true
echo "MMRR_DATA_ROOT=$MMRR_DATA_ROOT"
echo "MMRR_OUTPUT_ROOT=$MMRR_OUTPUT_ROOT"
echo "MMRR_SHARED_ROOT=$MMRR_SHARED_ROOT"
