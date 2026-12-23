#!/usr/bin/env bash
# Offline noise sweep for the cavity-cloud fit (no replays): leave-one-out pivot error
# estimate on the six +-1 mm runs, for each cloud noise level and point fraction.
# Usage: bash sweep_noise.sh REFERENCE_SEG_NRRD DIRECTIONS_RUNS OUT_TXT
set -euo pipefail
REF=$1; RUNS=$2; OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
: > "$OUT"
for keep in 0.3 0.05; do
  for sigma in 0.1 0.2 0.3 0.5 0.75 1.0; do
    echo "## sigma $sigma keep $keep" | tee -a "$OUT"
    python3 "$HERE/correct.py" loo --strict --reference "$REF" --runs "$RUNS" --sigma "$sigma" --keep "$keep" --trials 5 | grep -E "mean residual" | tee -a "$OUT"
  done
done
