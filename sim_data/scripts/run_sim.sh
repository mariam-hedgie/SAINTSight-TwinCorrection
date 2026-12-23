#!/usr/bin/env bash
# Start one simulated run in tmux (inside the VM / WSL, after build.sh).
#
#   bash sim_data/scripts/run_sim.sh gt <run_id> <motion.csv>   # run A: true poses, stereo video + GT voxels
#   bash sim_data/scripts/run_sim.sh baseline <run_id>          # run B: same run, tracker-error poses (motion_tracker.csv)
#   bash sim_data/scripts/run_sim.sh calib <calib_id>           # ChArUco calibration sequence
#
# Like saint_demo.sh, each pane has its command typed in but not run. Press Enter in
# order: 1) AMBF (top), 2) recorder (bottom left), 3) pose publisher (bottom right).
# When the publisher prints "done", press Ctrl+C in the recorder pane, then close AMBF.
#
# Output goes to $SIM_OUT (default: <lab folder>/data/sim), outside the repo.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="$(dirname "$HERE")"
REPO="$(dirname "$SIM_DIR")"
source "$REPO/scripts/config.sh"

MODE="${1:?mode: gt | baseline | calib}"
RUN_ID="${2:?run id}"
SIM_OUT="${SIM_OUT:-$LAB_DIR/data/sim}"
SAINT_DIR="$SRC_WS/src/saint/volumetric_drilling_saint"
CPF="${CPF:-$SAINT_DIR/resources/ros2_test_assets/main_camera_info.yaml}"
DRILL_TF="${DRILL_TF:-$SAINT_DIR/resources/ros2_test_assets/phantom01/motions/tf_config.yaml}"
# Launch-file indices: 8 = 1 mm drill (SI units), 13 = phantom01. Add 6 back if the
# SAINT GUI plugins need their own stereoLR camera.
LAUNCH_IDX="${LAUNCH_IDX:-8,13}"
PY="python3"
T() { $PY - "$1" <<'PYEOF'
import sys, yaml; t = yaml.safe_load(open(sys.argv[1]))
print(" ".join([t["images"]["left"], t["images"]["right"], t["drill_pose"], t["voxels_removed"],
                t["volume_info"], t["board_pose"], *t["extra"]]))
PYEOF
}

case "$MODE" in
  gt|calib) OUT="$SIM_OUT/$([[ $MODE == calib ]] && echo calib || echo runs)/$RUN_ID" ;;
  baseline) OUT="$SIM_OUT/runs/$RUN_ID" ;;
  *) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
mkdir -p "$OUT"

set +u; source "$REPO/scripts/env.sh" >/dev/null 2>&1 || true; set -u
$PY "$HERE/make_rig.py" --truth-out "$OUT/sealed/camera_truth.yaml"
ADFS="$SIM_DIR/adf/microscope_stereo.yaml"
TOPICS="$(T "$SIM_DIR/config/topics.yaml")"
TF_LIST="$DRILL_TF"

case "$MODE" in
  gt)
    MOTION="${3:?motion csv}"
    cp "$MOTION" "$OUT/motion_true.csv"
    PUB="$PY $HERE/publish_poses.py $OUT/motion_true.csv"
    BAG="$OUT/bag"
    ;;
  baseline)
    [[ -f "$OUT/motion_tracker.csv" ]] || { echo "Make $OUT/motion_tracker.csv first (apply_tracker_error.py)" >&2; exit 1; }
    PUB="$PY $HERE/publish_poses.py $OUT/motion_tracker.csv"
    BAG="$OUT/baseline/bag"
    ADFS=""   # no stereo cameras needed: only the twin's removed voxels matter here
    TOPICS="$($PY -c "import yaml;t=yaml.safe_load(open('$SIM_DIR/config/topics.yaml'));print(t['drill_pose'],t['voxels_removed'],t['volume_info'],'/clock')")"
    mkdir -p "$OUT/baseline"
    ;;
  calib)
    $PY "$HERE/make_charuco.py" --cpf "$CPF" --poses-out "$OUT/calib_poses.csv"
    ADFS="$ADFS,$SIM_DIR/adf/charuco/charuco_board.yaml"   # CHECK: -a takes a comma-separated list
    TF_LIST="$SIM_DIR/config/tf_calib.yaml"
    LAUNCH_IDX="${LAUNCH_IDX_CALIB:-13}"   # phantom only, as background; no drill
    PUB="$PY $HERE/publish_poses.py $OUT/calib_poses.csv --topic /sim_data/charuco_board/pose --frame-id world --hold 1.0"
    BAG="$OUT/bag"
    ;;
esac
[[ -e "$BAG" ]] && { echo "$BAG exists; pick a new run id" >&2; exit 1; }

# Provenance for the paper: what produced this run.
{
  echo "mode: $MODE"; echo "run_id: $RUN_ID"; echo "created: $(date -Iseconds)"
  echo "launch_indices: '$LAUNCH_IDX'"; echo "cpf: $CPF"; echo "tf_list: $TF_LIST"
  echo "commits:"
  for d in "$REPO" "$SAINT_DIR" "$SRC_WS/src/ambf"; do
    echo "  $(basename "$d"): $(git -C "$d" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$d" diff --quiet 2>/dev/null || echo ' (dirty)')"
  done
} > "$OUT/meta_${MODE}.yaml"

AMBF_CMD="cd '$SAINT_DIR' && ambf_simulator --launch_file launch.yaml -l $LAUNCH_IDX ${ADFS:+-a $ADFS} --mute true --nt 1 --tf_list $TF_LIST --cpf $CPF"
REC_CMD="ros2 bag record -s mcap -o '$BAG' $TOPICS"

S="sim_$MODE"
tmux kill-session -t "$S" 2>/dev/null || true
P1="$(tmux new-session -d -P -F '#{pane_id}' -s "$S" -c "$REPO" bash)"
P2="$(tmux split-window -v -P -F '#{pane_id}' -t "$P1" -c "$REPO" bash)"
P3="$(tmux split-window -h -P -F '#{pane_id}' -t "$P2" -c "$REPO" bash)"
for p in "$P1" "$P2" "$P3"; do tmux send-keys -t "$p" "source '$REPO/scripts/env.sh'" Enter; done
tmux send-keys -t "$P1" "$AMBF_CMD"
tmux send-keys -t "$P2" "$REC_CMD"
tmux send-keys -t "$P3" "$PUB"
tmux select-pane -t "$P1"
echo "Output: $OUT"
[[ -n "${TMUX:-}" ]] && tmux switch-client -t "$S" || tmux attach -t "$S"
