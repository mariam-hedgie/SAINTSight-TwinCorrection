# sim_data: simulated stereo microscope data with ground truth

Design and decisions: [DESIGN.md](DESIGN.md). Run everything inside the VM / WSL from the
repo root, after `bash scripts/build.sh`. Output goes to `<lab folder>/data/sim/`, not the repo.

## Layout

| Path | What |
|---|---|
| `config/rig.yaml` | Sim microscope: resolution, focal, baseline (from Juan's C2 calibration) |
| `config/charuco.yaml` | Virtual board + calibration pose sequence (same board as Juan's C2) |
| `config/topics.yaml` | Topics recorded into each bag |
| `config/tf_calib.yaml` | Moves the board from `/sim_data/charuco_board/pose` |
| `saintsim/` | Helpers: rig -> ADF, voxel index -> phantom points, motions, bag reading |
| `scripts/` | Command-line steps below |
| `your_parts/` | **Your research pieces** (calibration, reconstruction, correction, error model, metrics) |
| `tests/` | `python3 -m pytest sim_data/tests -q` (no ROS needed) |

## One-time setup

```bash
source scripts/env.sh
pip install -r sim_data/requirements.txt
sudo apt install ros-jazzy-rosbag2-storage-mcap
```

## Workflow

**1. Calibration sequence** (board in front of the sim microscope)
```bash
bash sim_data/scripts/run_sim.sh calib calib01
# Enter in: AMBF pane, recorder pane, publisher pane. Ctrl+C the recorder when the publisher says done.
python3 sim_data/scripts/export_calib_images.py ../data/sim/calib/calib01
```

**2. Motion** (recorded or scripted)
```bash
# recorded: any Atracsys CSV, e.g. $SAINT_DIR/resources/ros2_test_assets/phantom01/motions/atracsys_touching_surface.csv
# scripted:
python3 sim_data/scripts/make_motion.py spiral --entry X Y Z --axis 0 0 -1 \
    --tf-config $SAINT_DIR/resources/ros2_test_assets/phantom01/motions/tf_config.yaml \
    --out sim_data/motions/spiral01.csv
```

**3. Run A: ground truth** (true poses, stereo video + removed voxels)
```bash
bash sim_data/scripts/run_sim.sh gt run01 sim_data/motions/spiral01.csv
python3 sim_data/scripts/export_gt.py ../data/sim/runs/run01
```

**4. Run B: tracker-only baseline twin** (needs your error model)
```bash
python3 sim_data/scripts/apply_tracker_error.py ../data/sim/runs/run01/motion_true.csv \
    ../data/sim/runs/run01/motion_tracker.csv --seed 0
bash sim_data/scripts/run_sim.sh baseline run01
python3 sim_data/scripts/export_gt.py ../data/sim/runs/run01 --baseline
```

**5. Your method, then score**
```bash
python3 sim_data/scripts/evaluate.py ../data/sim/runs/run01 --corrected my_corrected.npz --calib my_calib.yaml
```

## Rules for the pipeline

- Code in `your_parts/` must never read `sealed/`. Only `evaluate.py` does.
- The twin's phantom must reset between run A and run B (restart AMBF; both runs start from the intact phantom).

## First-run checks (marked `CHECK` in the code)

1. `ros2 topic list` while AMBF runs: fix `config/topics.yaml` if camera or plugin topic names differ.
2. `-a` with two ADFs (calib mode): confirm AMBF accepts a comma-separated list.
3. Voxel index -> position: drill one spot, open `gt/removed_cumulative.ply` next to the phantom mesh, check it lines up.
4. Camera model: project a known point with `sealed/camera_truth.yaml` and compare with the render (FOV axis, pixel centre, image flip).
5. Board texture: marker IDs detected in an exported calib image (`cv2.aruco`).
6. Rendering speed at 1920x1080 in the VM: raise `publish_interval` in `rig.yaml` if frames drop.
7. Timestamps: if AMBF publishes `/clock`, run the publisher with `--ros-args -p use_sim_time:=true`.
