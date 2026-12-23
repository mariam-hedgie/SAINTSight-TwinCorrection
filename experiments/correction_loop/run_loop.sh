#!/usr/bin/env bash
# Closed loop in WSL (see ../calibration_sensitivity/WRITEUP.md for the environment).
# Usage: bash run_loop.sh DIRECTIONS_RUNS CLIP_CSV EXPERIMENT_DIR OUT_DIR
# DIRECTIONS_RUNS holds default/ and the six pivot_*mm/ runs. OUT_DIR gets the new runs.
set -euo pipefail
RUNS=$1; CLIP=$2; E=$3; OUT=$4
HERE=$(cd "$(dirname "$0")" && pwd)
CS=$HERE/../calibration_sensitivity
REF=$E/input_backup/PL10_D00_box_dental.seg.nrrd
SIGMA=${SIGMA:-0.2}; KEEP=${KEEP:-0.3}
mkdir -p "$OUT/twins" "$OUT/fixed" "$HERE/results"
REPORT=$HERE/results/loop_sigma${SIGMA}.txt
: > "$REPORT"

# Held out: combined-axis errors that are not among the six used to fit J.
declare -A HELD=( [held_a]="0.8 -0.6 0.5" [held_b]="-0.5 0.7 -0.8" )
for n in "${!HELD[@]}"; do
  [ -d "$OUT/twins/$n" ] || python3 "$CS/run_replay.py" "$CLIP" "$OUT/twins/$n" --experiment "$E" --pivot-offset-mm ${HELD[$n]}
done

applied='{"pivot_x+1mm":[1,0,0],"pivot_x-1mm":[-1,0,0],"pivot_y+1mm":[0,1,0],"pivot_y-1mm":[0,-1,0],"pivot_z+1mm":[0,0,1],"pivot_z-1mm":[0,0,-1],"held_a":[0.8,-0.6,0.5],"held_b":[-0.5,0.7,-0.8]}'
# plan needs every twin under one root
for d in "$RUNS"/pivot_*; do ln -sfn "$d" "$OUT/twins/$(basename "$d")"; done
python3 "$HERE/correct.py" plan --reference "$REF" --runs "$RUNS" --twin-root "$OUT/twins" \
  --twins pivot_x+1mm pivot_x-1mm pivot_y+1mm pivot_y-1mm pivot_z+1mm pivot_z-1mm held_a held_b \
  --applied "$applied" --sigma "$SIGMA" --keep "$KEEP" | tee "$OUT/plan_sigma$SIGMA.txt"

while read -r name x y z _; do
  dest=$OUT/fixed/${name}_sigma$SIGMA
  [ -d "$dest" ] || python3 "$CS/run_replay.py" "$CLIP" "$dest" --experiment "$E" --pivot-offset-mm $x $y $z
  {
    echo "== $name: uncorrected, then corrected (offset $x $y $z)"
    python3 "$CS/compare_volumes.py" "$RUNS/default" "$OUT/twins/$name" --reference "$REF" | grep "removed bone"
    python3 "$CS/compare_volumes.py" "$RUNS/default" "$dest" --reference "$REF" | grep "removed bone"
  } | tee -a "$REPORT"
done < "$OUT/plan_sigma$SIGMA.txt"
