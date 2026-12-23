#!/usr/bin/env bash
# Stage three tmux panes without starting AMBF, recording or motion.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../../scripts/config.sh"
export SAINT_DIR="${SAINT_DIR:-$SRC_WS/src/saint/volumetric_drilling_saint}"
export SIM_OUT="${SIM_OUT:-$HOME/saint_runs/sim}"
exec python3 "$here/prepare_run.py" "$@" --indices 10,13 \
    --burr_diameter_mm 3.6 --voxel_removal_threshold 60
