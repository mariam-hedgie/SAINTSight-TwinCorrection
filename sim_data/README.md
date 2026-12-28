# Week 1 simulation

Run from the repo root with the pinned sibling repositories present. Mac tests need the
Python dependencies in `sim_data/requirements.txt`. ROS commands run only in the VM or WSL.
The tracker model in `twin_correction/tracker_error.py` runs on the Mac without ROS.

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
python3 "$S/check_run.py" "$A" --camera-only
# Stop if either CameraInfo check fails.
python3 "$S/export_gt.py" "$A"
python3 "$S/check_run.py" "$A"
```

Repeat under a new ID with `"$A/motion_true.csv"` as input and no further clipping.
Run all three Python commands on the new folder. The checker returns failure when snapshots
are absent for a drilling run. Record the before snapshot before the first pose and
the after snapshot after settling by including `--snapshots`.

## Optional microscope burr check

This separate diagnostic detects a dark, round burr in each rectified eye and returns
the two centre pixels or a missing observation. It uses no tracker pose to choose a
candidate. The size, darkness and row tolerances are provisional for the simulated sphere.

```bash
# Mac check with ideal circles, the default rig and the first 5 s of phantom01 motion
python3 sim_data/scripts/check_burr.py --synthetic

# VM only, after CameraInfo, eye ordering and orientation pass for the GT run
python3 "$S/check_burr.py" --pair "$A/gt/left.png" "$A/gt/right.png"
python3 "$S/check_burr.py" --gt-run "$A" > "$A/gt/synthetic_detections.json"
python3 "$S/score_burr.py" "$A" "$A/gt/synthetic_detections.json" "$A/burr_review" --review
```

Use the same `--rig` calibration config as at capture. This expects the schema of
`sim_data/config/rig.yaml`. The synthetic mode compares a clean projection and a
+1 mm marker-x pivot bias against the same image detections. Its ideal circles omit
contact, occlusion and lighting. The bag mode reports timed pixel pairs and misses.
Check a sample by hand for false matches. Acceptance alone cannot establish accuracy.
For a tracker comparison, synchronize timestamps and independently register the camera.
The visual target is the burr centre. The calibrated pivot and the contact point can differ.
Use `--review` to save up to three accepted and three missed stereo pairs per phase
for inspection before and during contact. The cross marks the detector's centre. The score report uses the interval from
first to last removal as a proxy, excludes unmatched frames and uses the closest GT pose
per eye within 10 ms. It requires a complete ordered GT pose stream. Confirm the simulator's
coincident centre and pivot, visibility, eye order and timing before using `--verified`
to produce `tip_cv_ambf.png` in a new output folder. To check a synthetic error variant,
add `--variant synthetic_E7_r22` to the scorer. It uses only the sealed pre-registration
trajectory for that prediction. Keep detection image-only and independent of this scorer.
If this optional experiment fails, log it and continue with the baseline runs.

Every drilling run first publishes its first pose and holds it for 3 s before the
`before` snapshot. The jump from the drill's spawn point to that pose can cut bone, by an
amount that changes between runs. The checker and exporter ignore everything removed before
the second pose. Do not compare these runs with runs recorded without the hold.
The checker also fails a run whose drill falls more than 5 mm behind its commanded tip after
the motion starts (read from `physics_log.csv`). This happened when the start pose was
outside the bone volume: on entering it, the drill jumped 23 mm back and cut bone catching up.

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

Use one shared 5 s GT clip of phantom01 and one fresh folder per variant. Generate this
week's 16 synthetic configurations from the repo root in the VM.

```bash
python3 "$S/plan_experiments.py" "$SIM_OUT/synthetic_configs" --run-id run01 --experiment 1
```

Follow the printed commands one at a time. Skip the GT block if it already passed.
Run synthetic_E0 manually first. Check its recording and export. E1 adds +1 mm along
marker x, E2 adds 1 mm per axis of landmark noise on five touches, and E3 adds 1 mm
of slow drift (provisional, not measured) with a new direction each second. E4–E7
combine these sources. Match each of seeds 22, 23 and 24 across E2, E4, E6 and E7.
The freeplay draw stays fixed. Each run logs actual draws and shifts in sealed/error_truth.yaml.
Omit --experiment in a fresh directory to also generate the later sweeps, including the
12 pivot directions and sizes on a second motion following the P1 experiment.

The recorded motion is the reference. The model returns the trajectory
the tracker-only twin would infer. All pose translations and shifts between functions use metres.

- Pivot adds a fixed marker-frame bias to the calibrated tip. Set `offset_mm` in mm.
- Registration draws noise once per run on `count` distinct touches, using `sigma_mm` per
  world axis. The phantom stays fixed while the relative drill pose changes.
- Freeplay models a burr that can move sideways relative to the marker. The returned
  error is the estimated tip minus the actual tip. Set `size_mm` to the maximum one-sided
  displacement and `axis_marker` to a verified unit shaft direction in marker coordinates.
  Both synthetic models are provisional, not measured.
  - `drift` smoothly interpolates between seeded random lateral directions every
    `interval_s` seconds. This can move even when the drill is still.
  - `motion` assumes the burr lags the nominal tip's lateral motion. It uses the dataset's
    `pivot_marker_m` (metres) to include rotation about the marker. This backlash model
    starts at zero, accumulates lateral steps up to the cap and holds its lag at rest.
    Each step projects the lag back onto the current shaft's transverse plane.

For a bench axis, subtract two pivot positions measured at different shaft lengths with
the marker mounting unchanged, then normalize the difference. The two lateral models
are invariant to reversing the shaft direction up to the random realization.
For the simulator, check the tip frame's x-axis expressed in the marker frame against
the shaft cursors in `DrillManager::toolCursorsPosUpdate`. The mesh has a separate rotation.

After E0, an optional interactive runner accepts explicit variant names. It checks
the GT and E0, refuses existing destinations and stops on a failed command. Run it
outside tmux. Finish and exit all staged panes for each variant before the next one.
This example selects two runs. Skip any variants already run manually.

```bash
python3 "$S/run_variants.py" run01 "$SIM_OUT/synthetic_configs" synthetic_E1 synthetic_E2_r22
```

Each folder has its own `meta.yaml`, TF and bag. Only run validation and scoring tools
may read sealed files. Never pass them to `twin_correction/`. Evaluate every `baseline/<variant>/gt` export after
checking the runs. An empty baseline folder or incomplete exports fail the check.
Voxel counts use unique indices on a common grid. Extra and missed volumes are the
two directional set differences in mm³. Registration displacement is evaluated at
the true tip halfway through the sampled clip, a fixed site proxy for all runs. Replace I J K with the original hand prediction.

```bash
python3 "$S/evaluate.py" "$A"
python3 "$S/make_week1_figures.py" ../overleaf_drafts/week1 --gt "$A" \
  --repeat "$SIM_OUT/runs/repeat" --calib "$SIM_OUT/calib/calib01" \
  --spot "$SIM_OUT/runs/spot" --prediction I J K --variant synthetic_E7_r22
```

## P1 pivot cross-check

Use P1's own timed CSV and experiment directory. The replay script must receive a new
output directory and zero additional pivot bias. Compare against a matching P1 default.

```bash
E="$(cd ../data/P1-with-assistance && pwd)"
C=experiments/calibration_sensitivity
R="$SIM_OUT/p1"
mkdir -p "$R"
python3 "$C/bag_to_csv.py" "$E/recordings/20261014_175256/rosbag" "$R/clip.csv" --start 98.5 --duration 30
python3 "$S/apply_tracker_error.py" "$R/clip.csv" "$R/xplus/poses.csv" --tf-config "$E/config/tf_config_drill.yaml" --pivot-offset-mm 1 0 0
python3 "$C/run_replay.py" "$R/xplus/poses.csv" "$R/replay_xplus" --experiment "$E" \
  --saint-repo "$SAINT_DIR" --pivot-offset-mm 0 0 0
```

For a later P1 registration variant, pass `--landmarks "$E/config/registration_output.json"`.
