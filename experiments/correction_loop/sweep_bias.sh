#!/usr/bin/env bash
# Offline bias sweep for the cavity-cloud fit (no replays): leave-one-out pivot error
# estimate on the six +-1 mm runs when the whole measured cloud is shifted rigidly
# (camera pose error or stereo depth offset). Noise fixed at 0.2 mm, 30% of points.
# Usage: bash sweep_bias.sh REFERENCE_SEG_NRRD DIRECTIONS_RUNS OUT_TXT
set -euo pipefail
REF=$1; RUNS=$2; OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
: > "$OUT"
for mag in 0.25 0.5 1.0; do
  for ax in "1 0 0" "0 1 0" "0 0 1" "0.577 0.577 0.577"; do
    set -- $ax
    b="$(python3 -c "print(' '.join(str(round($mag*v,3)) for v in ($1,$2,$3)))")"
    echo "## bias $b" | tee -a "$OUT"
    python3 "$HERE/correct.py" loo --strict --reference "$REF" --runs "$RUNS" --sigma 0.2 --keep 0.3 --trials 5 --bias $b | grep -E "mean residual" | tee -a "$OUT"
  done
done
