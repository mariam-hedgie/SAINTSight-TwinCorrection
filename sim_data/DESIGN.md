# Simulated stereo data for twin correction (design draft)

Original design draft. See [README.md](README.md) for the current week 1 commands.

## Goal

Adnan's ask: start simulated data in parallel with lab work. Produce stereo microscope
video of drilling in AMBF/volumetric_drilling, with camera parameters treated as unknown
(calibration stays in the pipeline), plus ground-truth (GT) point clouds of removed voxels,
so the vision-based twin correction can be scored against GT before the physical experiment.

## What already exists upstream (read-only, used as is)

- `volumetric_drilling` publishes removed voxels on
  `/ambf/env/plugin/volumetric_drilling/voxels_removed` (`Voxels`: header + voxel indices +
  colors) and the volume pose/size on `.../volume_info` (`VolumeInfo`: pose, dimensions,
  voxel_count; latched). Removal is capped at 60 voxels per physics step by default.
- AMBF cameras publish `/ambf/env/cameras/<name>/ImageData` (and `DepthData` if enabled).
- `ambf_simulator -a <file.yaml>` loads extra ADF files from any path, so our camera and
  board ADFs can live in our repo without editing Juan's repo.
- `scripts/ros2_tools/publish_recorded_data_ros2.py` replays recorded drill motion (used by
  saint_demo.sh); `data_record_only_voxels.py` is a minimal ROS 2 voxel recorder to learn from.

## Pipeline

```
 [motion source] --drill pose--> [AMBF + SAINT twin] --stereo images, voxels_removed--> [recorder]
                                                                                           |
   calib run (ChArUco)  ---------------------------------------------------------------->  |
                                                                                           v
                                                             runs/<run_id>/ (bag + sealed GT)
                                                                                           |
                                [exporter] -> GT point clouds (phantom frame), PNG/PLY views
                                                                                           |
          [YOUR CODE] calibrate -> stereo depth -> cloud in phantom frame -> correct twin
                                                                                           |
                                                     [evaluator] -> metrics vs GT, vs baseline
```

## Decisions (defaults = recommended)

1. Format [decided]: rosbag2 (mcap), same topics as real recordings. Offline exporter writes
   PNG/PLY/NPZ for inspection.
2. Cameras [decided]: new stereo ADF matching the real microscope (1920x1080, the same
   sensor size as C2 images; baseline and focal from Juan's C2 calibration once we read it).
   True intrinsics/extrinsics go only to `runs/<run_id>/sealed/camera_truth.yaml`, which the
   correction code must not read (only validation and scoring tools do).
3. Calibration [decided]: virtual ChArUco board ADF (textured plane, vertical), moved through
   a set of poses in a separate "calib" run; images saved like `C2/data/left_XXXX.png`.
4. GT frame [decided]: phantom (volume) frame, meters. point = R_vol * ((idx + 0.5) * dims /
   voxel_count - dims/2) + t_vol, then expressed relative to the volume pose. (Index origin
   convention to be checked against the plugin before trusting it; see TODO in code.)
5. Motion [decided]: both replayed recordings and scripted paths (line, spiral, slow
   sinusoid matching the sync check Adnan described).
6. Twin error [decided]: two runs. Run A = true poses -> video + GT. Run B = same motion with
   a tracker error model -> open-loop baseline twin. Error model is Mariam's design.

## Run folder layout

Outside the repo, in `$SIM_OUT` (default `~/saint_runs/sim`).

```
runs/<run_id>/
  meta.yaml, tf.yaml, camera.yaml, topics.yaml   run settings and provenance
  motion_true.csv
  bag/                   rosbag2 (mcap): stereo images, drill pose, voxels_removed, volume_info
  sealed/camera_truth.yaml, sealed/camera_info/   validation only
  before/, after/         optional saved PNG stacks
  gt/removed_voxels.npz  per-event: stamp, indices, points_phantom (N x 3, m)
  gt/removed_cumulative.ply
  baseline/<variant>/    motion_tracker.csv, sealed/error_truth.yaml, meta.yaml, bag/, gt/, snapshots
calib/<calib_id>/bag/, images/left_XXXX.png, right_XXXX.png, sealed/camera_truth.yaml
```

## Who writes what

Scaffold for review includes camera and board ADFs, launch helper script, recorder node,
motion generator, exporter (voxel index -> phantom-frame cloud), evaluator harness, run layout.

The tracker error model for run B is implemented in `sim_data/twin_correction/tracker_error.py`.
The following later-week functions remain stubs in `sim_data/twin_correction/`.
- Stereo calibration on sim ChArUco images (or plugging in Juan's OpencvCameraCalibration).
- Stereo depth / point cloud from the rectified pair (classical SGBM vs FoundationStereo).
- Registering the reconstructed surface to the twin and the correction update.
- Metric definitions (e.g. Chamfer, Dice on removed volume, per-region error).

## Open checks

- Does the plugin's voxel index map to voxel centres with origin at the volume corner? Check
  with a one-voxel test before trusting GT.
- Rendering speed at 1920x1080 in the VM (may need lower publish rate or 960x540 for drafts).
- Keep use_sim_time off and verify overlap of system-time headers in the VM.
