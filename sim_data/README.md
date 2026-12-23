# Week 1 simulation

Run from the repo root with the pinned sibling repositories present. Mac tests need the
Python dependencies in `sim_data/requirements.txt`. ROS commands run only in the VM or WSL.
The four research functions in `your_parts/tracker_error.py` are intentionally unfinished.

```bash
python3 -m pytest sim_data/tests -q
```

## VM launch

After the workspace build, source the environment and set an external output root.

```bash
source scripts/env.sh
export SIM_OUT="$HOME/saint_runs/sim"
python3 -m pip install -r sim_data/requirements.txt
sudo apt install ros-jazzy-rosbag2-storage-mcap
S=sim_data/scripts
P="$SAINT_DIR/resources/ros2_test_assets/phantom01"
M="$P/motions/atracsys_touching_surface.csv"
A="$SIM_OUT/runs/run01"
```

Use a fresh ID and restart AMBF with an intact phantom for each run. The launcher stages
three commands. Press Enter in the top pane, wait for initialization, start the lower left
recorder and wait for the subscriptions, then start the lower right publisher. Wait for
`done` before Ctrl+C in the recorder. Close AMBF and exit the panes before reusing that
mode. `--prepare-only` creates the run folder and commands without tmux. Use a scratch ID.

## Spot, true run and repeat

For the spot, supply a shallow scripted path from `make_motion.py` using the phantom01 TF
and an off-centre entry in world metres. Predict a volume index by hand before inspecting
any removals. Use the same gt procedure with ID `spot`, then add `--prediction I J K`
to `check_run.py`. It checks membership and the exported PLY against PNG and bag indices.
Contact may remove multiple voxels.

```bash
bash "$S/run_sim.sh" gt run01 "$M" --start 0 --duration 5 --snapshots
python3 "$S/export_gt.py" "$A"
python3 "$S/check_run.py" "$A"
```

Repeat under a new ID with `"$A/motion_true.csv"` as input and no further clipping.
Run both Python commands on the new folder. The checker returns failure when snapshots
are absent for a drilling run. Record the before snapshot before the first pose and
the after snapshot after settling by including `--snapshots`.

## Calibration

```bash
bash "$S/run_sim.sh" calib calib01
python3 "$S/check_run.py" "$SIM_OUT/calib/calib01"
python3 "$S/export_calib_images.py" "$SIM_OUT/calib/calib01"
```

The calibration camera and board move together above the phantom. Check marker IDs
and orientation in both eyes. CameraInfo is recorded separately under `sealed/`.
Keep system time enabled. Check live names, rates, image orientation, projection,
voxel completeness and the burr diameter printed in `ambf.log` on the first VM run.

## Tracker variants

Use a distinct variant for each error source and combination. Start with all sources off.
For enabled sources provide `--config PATH` to the error script after completing the TODOs.
Set registration noise, freeplay axis, model and size explicitly when applicable.

```bash
B="$A/baseline/off"
python3 "$S/apply_tracker_error.py" "$A/motion_true.csv" "$B/motion_tracker.csv" --seed 0
bash "$S/run_sim.sh" baseline run01 --variant off --snapshots
python3 "$S/export_gt.py" "$B"
python3 "$S/check_run.py" "$B"
```

Each folder has its own `meta.yaml`, TF and bag. Only run validation and scoring tools
may read sealed files. Never pass them to `your_parts/`. Use the week 1 overlap command
after checking all runs. Replace I J K with the original hand prediction.

```bash
python3 "$S/make_week1_figures.py" ../overleaf_drafts/week1 --gt "$A" \
  --repeat "$SIM_OUT/runs/repeat" --calib "$SIM_OUT/calib/calib01" \
  --spot "$SIM_OUT/runs/spot" --prediction I J K --variant combined
```

## P1 cross-check after pivot implementation

Use P1's own timed CSV and experiment directory. The replay script must receive a new
output directory and zero additional pivot bias. Compare against a matching P1 default.

```bash
E="$(cd ../data/P1-with-assistance && pwd)"
C=experiments/calibration_sensitivity
R="$SIM_OUT/p1"
mkdir -p "$R"
python3 "$C/bag_to_csv.py" "$E/recordings/20261014_175256/rosbag" "$R/clip.csv" --start 98.5 --duration 30
python3 "$S/apply_tracker_error.py" "$R/clip.csv" "$R/xplus/poses.csv" --pivot-offset-mm 1 0 0
python3 "$C/run_replay.py" "$R/xplus/poses.csv" "$R/replay_xplus" --experiment "$E" \
  --saint-repo "$SAINT_DIR" --pivot-offset-mm 0 0 0
```

For a later P1 registration variant, pass `--landmarks "$E/config/registration_output.json"`.
