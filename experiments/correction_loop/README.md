# Correction loop (first test, simulated cavity cloud)

Does a cavity point cloud recover a known pivot error? 2026-12-21, Juan's P1 clip, same 30 s replay as `calibration_sensitivity`.

**Result:** with an injected 0.8 to 1.2 mm pivot error, Dice of the removed bone goes from 0.80 to 0.85 back up to 0.94 to 0.98 after one correction. It does not reach 1.0, and this is not yet real stereo.

| Injected error (marker frame, mm) | Dice before | Dice after | Hausdorff before / after (mm) |
|---|---|---|---|
| +x 1 | 0.838 | 0.964 | 1.16 / 0.78 |
| -x 1 | 0.850 | 0.950 | 1.31 / 0.70 |
| +y 1 | 0.822 | 0.971 | 1.26 / 0.50 |
| -y 1 | 0.837 | 0.941 | 1.11 / 0.70 |
| +z 1 | 0.808 | 0.960 | 1.26 / 0.50 |
| -z 1 | 0.796 | 0.947 | 1.16 / 1.05 |
| held out (0.8, -0.6, 0.5) | 0.850 | 0.976 | 1.26 / 0.35 |
| held out (-0.5, 0.7, -0.8) | 0.797 | 0.950 | 1.75 / 1.05 |

Dice is default replay vs the replay with the error (before) or with the corrected pivot (after). Noise 0.2 mm, 30% of points kept, one noise draw, one run each. Output: `results/loop_sigma0.2.txt`.

## What it does

1. Twin = replay with the wrong pivot. "Measured" cavity = surface of the default replay's cavity, subsampled with Gaussian noise. This stands in for a stereo cloud.
2. Cavity cloud = walls and floor only (removed voxels touching bone that remains).
3. Translation-only ICP moves the measured cloud onto the twin's. The translation is in volume mm.
4. A 3x3 matrix J turns a marker-frame pivot offset into the cavity translation it causes. It is fitted from the six +-1 mm runs. The pivot error estimate is J^-1 times the translation.
5. The corrected offset (applied minus estimate) goes to `run_replay.py --pivot-offset-mm`, and the volume is scored against the default.

For the six axis cases J is refitted without that case. The two combined-axis cases are not among the six, so J never saw them.

## Honest limits

- **The measured cloud is not stereo.** It is the simulator's own cavity, so the cavity is exactly the right shape. Real FoundationStereo clouds add depth bias, holes, blood or dust and a pose from the microscope calibration. The 0.2 mm noise is a guess. FoundationStereo is not set up here (no torch in WSL, not in `external/`).
- **"Truth" is the default replay, not the real drilled phantom.** The earlier finding of a roughly 0.7 mm sideways offset between sim and real (`phantom_shape`) is not touched.
- **The cavity does not just shift.** Volume changes by about 20% with the error, and ICP leaves 0.2 mm RMS. That is why Dice stops near 0.95 to 0.97. Translation of the cavity cannot capture it.
- **J is a calibration from the same simulator** and holds because the replay uses the same marker orientations. J has singular values 1.12, 0.98, 0.67 mm per mm, so z-ish combinations are the weakest (the held-out cases show this: the worse one has the larger z component).
- **J only covers pivot error.** Other error sources (tracker, registration) are not tested.
- One clip, one noise level, one run each. Replays are not deterministic (repeat Dice 0.994).

## Commands

In WSL with the environment from the calibration writeup:

```bash
bash run_loop.sh ~/saint_runs/P1_directions_20261216 ~/saint_runs/P1_first30s/clip.csv $E ~/saint_runs/P1_correction
# noise level:  SIGMA=0.5 KEEP=0.1 bash run_loop.sh ...
```

Offline pieces: `python3 correct.py jacobian|loo|estimate|plan --help`. A leave-one-out check on the six cases alone gave a mean remaining pivot error of 0.35 mm from 1.00 mm.

## FoundationStereo setup (WSL, 2026-12-21)

- Code: `external/FoundationStereo` (NVlabs master, `6e88068`), cloned next to this repo and not edited.
- Python: `~/fs_venv` in WSL, torch 2.11 + CUDA 12.8. The repo pins torch 2.4.1, which has no kernels for the RTX 5070 Ti (sm_120), so the pins were not used. xformers and flash-attn are not installed (it falls back with a warning).
- Weights: `~/fs_weights/pretrained_models/{23-51-11,11-33-40}`, from the Google Drive folder in NVIDIA's readme (4.1 GB). Not in git.
- `stereo_depth.py` loads the checkpoint with `weights_only=True` and an explicit allowlist, instead of the repo's unrestricted `torch.load`.

```bash
source ~/fs_venv/bin/activate
python stereo_depth.py $E/recordings/20261014_175256/stereo_microscope.mp4 ~/fs_out/t110 --time 110 \
  --fs-dir /mnt/c/Users/TheAn/Documents/GitHub/external/FoundationStereo --ckpt ~/fs_weights/pretrained_models/23-51-11
```

Checked on one frame (110 s into the video, half resolution, a few seconds on the GPU): the video is 3840x1080 side by side, the split is right, and the disparity map looks plausible (phantom floor, drill, tool and hand separate cleanly). The output is disparity in pixels only. This is an uncalibrated sanity check, not a measurement.

## Metric cloud from the microscope (2026-12-21)

The recording holds no calibration and the video is raw (unrectified) side by side, so I reran Juan's stereo calibration on the C2 images (`data/raw/microscope_d7_c2.zip`) with his C2 settings (`flags=0` rectification, per his `microscope_calibration_notes.md`), in a separate venv `~/calib_venv`, output `~/calib_out`. Result: f 9493.5 px, baseline 26.51 mm, d_offs 492.2 px, stereo RMS 0.85 px (45 of 46 pairs). His notes give f 9523, baseline 26.6 mm, so this is close but not his exact output.

`stereo_depth.py --calib ~/calib_out` rectifies the pair, runs FoundationStereo at half resolution, and writes `cloud.npz` (left-rectified camera frame, mm) using Z = f B / (d + d_offs).

Checks on frames at 110 s and 125 s:
- Disparities are all positive (14 to 128 px), so nothing falls beyond the d_offs limit.
- Median depth is 470 mm, in line with the 426 to 487 mm board distance in his notes.
- A plane fit on an uncovered patch of stone (97% inliers) leaves 0.75 mm residual std, which is the noise to compare with a 6 to 7 mm deep channel.

```bash
python stereo_depth.py $D/stereo_microscope.mp4 ~/fs_out/rect_t125 --time 125 --calib ~/calib_out \
  --fs-dir /mnt/c/Users/TheAn/Documents/GitHub/external/FoundationStereo --ckpt ~/fs_weights/pretrained_models/23-51-11
```

Caveats:
- **The calibration is from a different session** than the drilling. If zoom or focus changed, f and Z scale together and the metric scale is off. Not checked.
- **Plane check is on one patch of one frame**, not a depth accuracy test against known geometry.
- **The frame at 125 s still shows only a short groove.** The channel develops later in the 241 s recording, but the replay clip only covers 98.5 to 128.5 s.

## Where the camera pose is not (searched 2026-12-21)

The microscope-to-volume transform is not stored anywhere in Juan's P1 data or the SAINT repos. What exists:

- **Phantom in the sim world:** `config/registration_output.json` gives the volume pose (position -0.0534, 0.0130, 0.0956 m; rpy -3.1386, 0.0120, -1.6716 rad), registered with the pointer. Fiducial errors are 0.1 to 0.5 mm.
- **Tool poses in that world:** `/atracsys/drill_marker/measured_cp` (replayed by `run_replay.py`) plus the pivot in `tf_config_drill.yaml`. `measured_cp` and `local/measured_cp` differ, and the marker definitions put the drill and pointer "reference: tower_marker", so the sim world is probably the tower marker frame. Not confirmed.
- **Tower marker:** `/atracsys/tower_marker/measured_cp` is static in the tracker frame (std 0.1 mm, at about z = 1.34 m). It tells us the frame the tools are expressed in, not where the microscope is.
- **Sim cameras are not the microscope.** `main_camera` in the launch/ADF is a viewpoint looking at the volume origin from (-0.686, 0.063, -0.021) m, and `stereoL/R` use a 50 mm eye separation. The real microscope baseline is 26.5 mm.
- **Hand-eye code exists but is for another setup.** `ambf_registration_plugin` has hand-eye calibration (robot vs marker), and `registration_pipeline/config/calibration_param_config.json` points at `hand_eye_X_0411.npy` on another machine (Twin-S, ZED camera). No microscope result is in the data.

So the camera pose has to be estimated. Two options that use data already here: (a) PnP between the drill tip's known 3D position (marker pose times pivot, in the sim world) and its 2D position in the left rectified image over many frames, or (b) PnP on the box corners and screw heads, whose 3D positions come from the registration and the phantom model. A static camera means one transform for the whole recording. Hand-clicking 2D points on a few frames is the quickest start. Not done.

## Next

1. Estimate the camera pose (see above) and bring the cloud into the volume frame.
2. Cut out the cavity: stone-surface plane minus the points that sit below it, with the drill and hand masked.
3. Swap that cloud in for `fake_stereo` in `correct.py` and sweep noise.

## Camera pose from the drill tip (2026-12-21, in progress)

Scripts: `batch_stereo.py` (stereo on every 2 s of the video), `tracker_tips.py` (tip from marker pose + pivot), `detect_tip.py` (auto tip), `fit_camera_pose.py` (RANSAC rigid fit with a nose-to-burr length), `camera_motion_check.py`.

- **Detection works** in the drilling frames (about 100 to 226 s): the end of the drill nose is found, the burr sits about 2 mm beyond it. It fails when no drill is in view and sometimes when a hand or marker arm dominates (about 69 of 120 frames give a tip, not all right).
- **The camera moved.** Floor distance is 457 mm up to 72 s, then 469 mm from 80 s on, and the view shifts by tens of pixels. Fit only frames after about 84 s. (Frames before 72 s are a different pose.)
- **The fit is not good enough yet.** After 84 s: 33 of 69 frames within 3 mm, rms 2.07 mm, L 2.1 mm. The offset scan is flat, so time sync is not resolved at 2 s sampling. The tracker tip only spans about 14 x 5 x 6 mm, so rotation is weakly constrained. A 2 mm residual is larger than the 1 mm errors being corrected.
- Not done: denser frames, detecting the burr ball directly, applying the pose to the cavity cloud.
