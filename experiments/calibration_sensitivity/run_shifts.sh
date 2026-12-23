#!/usr/bin/env bash
# Replay the 30 s clip with extra pivot shifts and score each against a default replay.
# Usage: bash run_shifts.sh DEFAULT_RUN CLIP_CSV EXPERIMENT_DIR OUT_DIR RESULTS_DIR
# Shifts are listed in SHIFTS as "name x y z" (marker frame, mm). Run inside the WSL env
# described in WRITEUP.md.
set -euo pipefail
DEF=$1; CLIP=$2; E=$3; OUT=$4; RES=$5
HERE=$(cd "$(dirname "$0")" && pwd)
REF=$E/input_backup/PL10_D00_box_dental.seg.nrrd
mkdir -p "$OUT" "$RES"
SHIFTS=${SHIFTS:-"
half_x+0.5 0.5 0 0
half_x-0.5 -0.5 0 0
half_y+0.5 0 0.5 0
half_y-0.5 0 -0.5 0
half_z+0.5 0 0 0.5
half_z-0.5 0 0 -0.5
combo_ppp_1.0 0.577 0.577 0.577
combo_pmp_1.0 0.577 -0.577 0.577
combo_ppp_0.5 0.289 0.289 0.289
combo_pmp_0.5 0.289 -0.289 0.289
"}
echo "$SHIFTS" | while read -r name x y z; do
  [ -z "${name:-}" ] && continue
  [ -d "$OUT/$name" ] || python3 "$HERE/run_replay.py" "$CLIP" "$OUT/$name" --experiment "$E" --pivot-offset-mm $x $y $z
  python3 "$HERE/compare_volumes.py" "$DEF" "$OUT/$name" --reference "$REF" | tee "$RES/default_vs_$name.txt"
done
