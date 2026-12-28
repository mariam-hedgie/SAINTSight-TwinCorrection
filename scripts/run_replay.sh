#!/usr/bin/env bash
# Replay a recorded SAINT experiment from Juan's pilot data: SAINT GUI, recorded stereo
# video and rosbag in three tmux panes (top, middle, bottom). Same as Juan's
# $SAINT_DIR/scripts/tmux/replay_data.sh, but paths come from config.sh and the arguments,
# and it fills in the data folder's config/gui_config.yaml for this machine.
#   bash scripts/run_replay.sh <data_dir> [recording]
# <data_dir>: downloaded experiment folder with config/ and recordings/,
#             e.g. ../data/P1-with-assistance
# [recording]: a folder in <data_dir>/recordings; default is the one with the largest rosbag.
# Then: Enter in the top pane (GUI) > check "experiment output" shows <data_dir> >
# Create Launch && Registration Files > Create TF Config > Run SAINT.
# When AMBF is up: Enter in the middle pane (video), then the bottom pane (rosbag).
# Quit: Ctrl+C in each pane, then tmux kill-session -t replay_data
set -euo pipefail
source "$(dirname "$0")/config.sh"

if [[ $# -lt 1 || $# -gt 2 ]]; then
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi

ROS_SETUP="$BUILD_DIR/install/setup.bash"
VENV="$BUILD_DIR/venv"
SAINT_ROOT="$SRC_WS/src/saint/volumetric_drilling_saint"
TOOLS="$LAB_DIR/python_tools"
GUI_SCRIPT="$TOOLS/Saint-analysis-utils/src/saint_gui/saint_gui_main.py"
CREATE_CFG="$TOOLS/Saint-analysis-utils/src/config_creation/create_saint_config.py"
NRRD_DIR="$TOOLS/nrrd_to_adf"

DATA_PATH="$(realpath "$1")"
CONFIG_DIR="$DATA_PATH/config"

# Use the given recording; otherwise the one with the largest rosbag (the full session).
if [[ $# -eq 2 ]]; then
  RECORDING="$2"
else
  RECORDING="$(for d in "$DATA_PATH"/recordings/*/rosbag; do
      [[ -d "$d" ]] && printf '%s %s\n' "$(du -sk "$d" | cut -f1)" "$(basename "$(dirname "$d")")"
    done | sort -rn | head -1 | cut -d' ' -f2)"
  if [[ -z "$RECORDING" ]]; then
    echo "No recordings with a rosbag found in $DATA_PATH/recordings" >&2
    exit 1
  fi
  n=$(find "$DATA_PATH/recordings" -mindepth 2 -maxdepth 2 -name rosbag -type d | wc -l)
  (( n > 1 )) && echo "Using the largest of $n recordings: $RECORDING (pass another name as the second argument)"
fi
RECORDING_DIR="$DATA_PATH/recordings/$RECORDING"

# Fail here with a clear message instead of inside a tmux pane.
missing=0
for p in "$ROS_SETUP" "$VENV/bin/activate" "$SAINT_ROOT" "$GUI_SCRIPT" "$CREATE_CFG" \
         "$NRRD_DIR/nrrd_to_adf.py" "$NRRD_DIR/update_seg_nrrd_data_from_pngs.py" \
         "$CONFIG_DIR/gui_config.yaml" "$RECORDING_DIR/rosbag"; do
  [[ -e "$p" ]] || { echo "Not found: $p" >&2; missing=1; }
done
[[ $missing -eq 0 ]] || { echo "Missing build or repos? Run fetch_repos.sh --latest and build.sh." >&2; exit 1; }
if ! "$VENV/bin/python" -c "import PyQt5" 2>/dev/null; then
  echo "PyQt5 missing (needed by the SAINT GUI): sudo apt install python3-pyqt5" >&2
  exit 1
fi
# ROS setup files read unset variables, so relax set -u inside this subshell.
if ! ( set +u; source "/opt/ros/$ROS_DISTRO/setup.bash" && source "$ROS_SETUP" && \
       ros2 pkg executables simulation_assisted_navigation_framework 2>/dev/null | grep -q video_replay ); then
  echo "video_replay is not built. Update and rebuild: bash scripts/fetch_repos.sh --latest && bash scripts/build.sh" >&2
  exit 1
fi

# Step 3 of Juan's replay_data.md: point gui_config.yaml at this machine (backup kept once).
"$VENV/bin/python" - "$CONFIG_DIR/gui_config.yaml" "$SAINT_ROOT" "$NRRD_DIR" "$CREATE_CFG" "$DATA_PATH" <<'EOF'
import os, shutil, sys, yaml
path, saint_root, nrrd_dir, create_cfg, data_path = sys.argv[1:]
if not os.path.exists(path + ".orig"):
    shutil.copy(path, path + ".orig")
with open(path) as f:
    cfg = yaml.safe_load(f)
cfg.setdefault("saint_config", {})["saint_root"] = saint_root
cfg["output_dir"] = data_path  # pre-fills "experiment output" in the GUI
backup_dir = cfg.get("output_dir_structure", {}).get("input_backup_dir", "input_backup")
for key in ("segmentation_path", "fiducials_path"):  # Juan's paths -> the copies in input_backup/
    if cfg.get(key):
        local = os.path.join(data_path, backup_dir, os.path.basename(cfg[key]))
        if os.path.exists(local):
            cfg[key] = local
sp = cfg.setdefault("script_paths", {})
sp["nrrd_to_adf_script"] = f"{nrrd_dir}/nrrd_to_adf.py"
sp["update_seg_nrrd_script"] = f"{nrrd_dir}/update_seg_nrrd_data_from_pngs.py"
sp["create_saint_config_script"] = create_cfg
with open(path, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"Updated {path} (original in {path}.orig)")
EOF

SESSION=replay_data
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session $SESSION is already open: tmux attach -t $SESSION, or tmux kill-session -t $SESSION" >&2
  exit 1
fi

# Each pane loads ROS, the build and the venv, then has its command typed but not run.
open_pane() {
  tmux send-keys -t "$1" "source '$REPO_DIR/scripts/env.sh'" Enter
  tmux send-keys -t "$1" "$2"
}
GUI_PANE="$(tmux new-session -d -P -F '#{pane_id}' -s "$SESSION" -c "$CONFIG_DIR" bash)"
open_pane "$GUI_PANE" "python '$GUI_SCRIPT' ./gui_config.yaml"
VIDEO_PANE="$(tmux split-window -v -P -F '#{pane_id}' -t "$GUI_PANE" -c "$RECORDING_DIR" bash)"
open_pane "$VIDEO_PANE" "ros2 run simulation_assisted_navigation_framework video_replay -s ."
BAG_PANE="$(tmux split-window -v -P -F '#{pane_id}' -t "$VIDEO_PANE" -c "$RECORDING_DIR" bash)"
open_pane "$BAG_PANE" "ros2 bag play rosbag --clock 100"

tmux select-layout -t "$SESSION" even-vertical
tmux select-pane -t "$GUI_PANE"
echo "The GUI's experiment output should show: $DATA_PATH"
tmux attach -t "$SESSION"
