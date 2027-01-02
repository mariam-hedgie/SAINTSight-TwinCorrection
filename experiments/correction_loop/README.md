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
- **Tool poses in that world:** `/atracsys/drill_marker/measured_cp` (replayed by `run_replay.py`) plus the pivot in `tf_config_drill.yaml`. `measured_cp` and `local/measured_cp` differ, and the marker definitions put the drill and pointer "reference: tower_marker", so the sim world is probably the tower marker frame. Confirmed for P1 on 2026-12-28 (ALIGNMENT.md), taking `local` to be the tracker frame.
- **Tower marker:** `/atracsys/tower_marker/measured_cp` is static in the tracker frame (std 0.1 mm, at about z = 1.34 m). It tells us the frame the tools are expressed in, not where the microscope is.
- **Sim cameras are not the microscope.** `main_camera` in the launch/ADF is a viewpoint looking at the volume origin from (-0.686, 0.063, -0.021) m, and `stereoL/R` use a 50 mm eye separation. The real microscope baseline is 26.5 mm.
- **Hand-eye code exists but is for another setup.** `ambf_registration_plugin` has hand-eye calibration (robot vs marker), and `registration_pipeline/config/calibration_param_config.json` points at `hand_eye_X_0411.npy` on another machine (Twin-S, ZED camera). No microscope result is in the data.

So the camera pose has to be estimated. Two options that use data already here: (a) PnP between the drill tip's known 3D position (marker pose times pivot, in the sim world) and its 2D position in the left rectified image over many frames, or (b) PnP on the box corners and screw heads, whose 3D positions come from the registration and the phantom model. A static camera means one transform for the whole recording. Hand-clicking 2D points on a few frames is the quickest start. Option (b) is blocked: the box CAD and screw coordinates are not in this repo or the data (see "Floor check" below for what the plate does give).

## Next

1. Bring the cloud into the volume frame with `results/camera_pose.json` and the phantom registration. Needs Mariam's frame conventions (is the sim world the tower marker frame, voxel index origin and flip, units).
2. ~~Cut out the cavity~~ Done (2026-12-23), see "Channel in the real cloud".
3. Swap that cloud in for `fake_stereo` in `correct.py`. Needs step 1, so it waits on the conventions.

## Camera pose from the drill tip (2026-12-22)

Scripts: `batch_stereo.py` (stereo on frames of the video), `tracker_tips.py` (tip from marker pose and pivot), `detect_tip.py` (auto tip and burr ball), `fit_camera_pose.py` (RANSAC rigid fit), `camera_motion_check.py`. Result in `results/camera_pose.json`.

- **The camera moved** between about 72 s and 80 s (floor distance 457 mm, then 469 mm; the view shifts). Only frames from 84 s on are fitted, as one pose. The 60 to 72 s frames belong to another pose.
- **Burr detection** (a Hough circle of 14 to 22 px radius just beyond the end of the nose) finds the ball in 76 of 138 frames with a tip, by eye right on the ball in the frames I checked. The rest fall back to nothing and are dropped.
- **Video to bag offset.** Scanning it with 1 s frame spacing gives a clear peak around -0.08 to -0.10 s (72 of 76 frames inside 3 mm), not the +0.03 s taken from the calibration writeup. The earlier 2 s spacing could not resolve it.

| Fit (frames from 84 s) | Frames used | Inliers within 3 mm | rms of inliers |
|---|---|---|---|
| nose end, offset +0.03 s (before) | 69 | 33 | 2.07 mm |
| nose end, 1 s frames, offset +0.03 s | 138 | 62 | 2.02 mm |
| burr ball, offset +0.03 s | 76 | 62 | 1.52 mm |
| burr ball, offset -0.10 s | 76 | 71 | 1.36 mm (median 1.23) |
| burr ball, offset -0.10 s, 2 mm limit | 76 | 61 | 1.18 mm |
| burr ball, offset -0.08 s (saved, 2026-12-28) | 76 | 72 | 1.33 mm (median 1.23) |

Tracked tip to detected burr centre: 2.1 mm along the drill axis (so the pivot tip is not the ball centre).

What this does and does not say:
- **Not sub-millimetre.** Typical residual is 1 to 1.4 mm, with many frames at 0.2 to 0.8 mm (115 to 150 s) and a few bad ones (190 s, 205 to 206 s at 11 to 14 mm, probably a wrong detection).
- **Part of the residual is the thing being measured.** The tracked tip carries the pivot error, the registration error and freeplay, so a perfect camera pose would still leave about the size of the pivot error. Using this pose to find a 1 mm pivot error from real clouds is therefore circular at the 1 mm level.
- **Tracked tip spread is small** (std 13 x 3.5 x 5 mm), so the rotation is weakly constrained. Treat the pose as provisional.
- Needs checking: the 1 mm frame spacing, and whether the offset really is negative (sign convention of bag time vs video time).

## Hand-eye data (asked Juan, 2026-12-22)

There is no microscope plus tracker hand-eye capture. Juan only has ChArUco datasets under the microscope (intrinsics and baseline). Farouk's 3D printed rig for tracked microscope capture is not finished; once it is, microscope and Atracsys data can be collected and `HandEye.py` (setup B) in `OpencvCameraCalibration` can give `T_tracker_cam` directly. Until then the camera pose comes from the drill tip (and phantom) in the recording, as above. Treat that pose as provisional.

## Noise sweep (2026-12-22)

Leave-one-out estimate of the pivot error from a noisy cavity cloud on the six 1 mm runs, with J refitted without the tested case (`sweep_noise.sh`, `results/noise_sweep_loo.txt`). Mean remaining pivot error, injected 1.00 mm:

| Cloud noise sigma (mm) | 0.1 | 0.2 | 0.3 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|
| 30% of points kept | 0.42 | 0.35 | 0.33 | 0.30 | 0.25 | 0.24 |
| 5% of points kept | 0.34 | 0.36 | 0.36 | 0.35 | 0.36 | 0.36 |

The remaining error does not grow with noise up to 1 mm. With thousands of points, random noise averages out of the translation estimate, so the 0.25 to 0.4 mm floor is the model: the cavity does not just shift (its volume changes about 20%), and J is fitted from the same simulator. Bias in depth (the weak axis for stereo) was not simulated and would behave differently from random noise. Only the offline estimate was swept; closed-loop Dice was run at 0.2 mm only.

## Channel in the real cloud (2026-12-23)

`real_cavity.py` fits the stone plate plane in the stereo cloud (left rectified camera frame, mm) and reports what sits below it. The plate outline and plane come from a reference frame (t = 100 s, no channel yet) because the camera is static after 84 s and colour masks fail once powder, glare and tools appear. Each later frame refits the plane on plate pixels near the reference plane. Output: `results/real_cavity_sweep.txt` (every 8 s from 100 to 228 s). A frame is shown as colour-coded height next to the left image if `--out-dir` is given.

- **The channel stands out clearly.** By 228 s the component below -2 mm covers 349 mm2 with median depth 5.5 mm (p90 5.8). It grows through the recording (47 mm2 at 116 s, 140 at 148 s, 274 at 196 s). Before drilling (100 and 108 s) nothing is found, which is the negative control. At 140 s only a shallow first pass exists (under the 2 mm threshold) and tools cover part of the plate, so nothing is found there either.
- **Noise floor on the flat stone** next to the channel is 0.1 to 0.5 mm (robust spread). A single plane does not follow the domed stone top exactly.
- **Outline fixed (2027-01-01).** The old colour limits cut off about half of the plate, so the channel area was about half (185 mm2) and the depth 5.2 mm. A corner of the plate behind the tool in the reference frame is still outside.
- **Depth looks too shallow.** Post-drill CT of the same session gives 6.6 mm over 420 mm2 when measured the same way (surface below a fitted plane, [channel_depth.py](../phantom_shape/channel_depth.py)), and 6.3 mm as removed thickness over all cut columns. So stereo reads about 1.1 mm too shallow. The cause is open. Drilling had finished by 228 s. Two networks, three settings, read 5.1 to 5.5 mm on the same frame, and on clean rendered channels they read 6.5 mm correctly ([stereo_compare](../stereo_compare/README.md)); single calibration errors change channel depth by under 0.1 mm in simulation ([calib_errors](../stereo_compare/calib_errors.md)). That includes a vertical mismatch like this pair's 2 px, though only on well-textured images. Still untested: powder on the floor, and low texture together with the mismatch.
- **Edges are soft** (a couple of mm of ramp at the walls), so wall points are less reliable than floor points. `cavity_surface` in the simulator has sharp walls.
- **Limits.** Frames with a tool over part of the channel find a partial channel (164 and 172 s, 41 mm2). 236 s has no usable plate pixels. Only 7 to 18 frames per check; no tracking of the channel across time.

So the first real-cloud question is answered for the camera frame: the channel is there, with sub-mm noise relative to its 5 mm depth. What it does not answer is whether it can be put in the volume frame to the 0.5 mm that the correction needs; that depends on the pose, below.

## Floor check on the tip-based pose (2026-12-23)

`floor_check.py` tests `results/camera_pose.json` without any tip detection. At 228 s the channel floor is unoccluded. While the drill cuts, the tracked tip is on that floor, or above it where the cut was not yet full depth, never below it. So project the tracked tip (pose, offset -0.08 s) into that frame and compare its height above the stone plane with the floor height at the same pixel. Output `results/floor_check.txt`.

- 192 samples (0.5 s steps, 116 to 224 s) land over the final channel.
- Tip minus floor: median +2.4 mm (above the floor, as expected while hovering or cutting a first pass), std 3.0 mm.
- **Lower envelope:** min -1.9 mm, p2 -0.4, p5 -0.3. So the pose does not put the tip below the floor by more than about half a millimetre for 95% of samples. That bounds a vertical (depth) pose error to roughly 0.5 mm in the direction that would put the tip too deep. It says nothing about error the other way (pose too high), and it inherits the stereo floor depth (5.5 mm, about 1 mm too shallow). If the true floor is deeper, the same check would allow the pose to be lower by that much.
- **Not tested:** in-plane position and rotation about the plate normal. The plate outline could constrain them, but its dimensions and screw positions are not in the repo and its place in the volume needs Mariam's frame conventions. The channel itself could (shape to shape), but that is the quantity the correction is trying to measure.

## Rigid bias sweep (2026-12-23)

`sweep_bias.sh` (`correct.py loo --bias x y z`, `results/bias_sweep_loo.txt`). The measured cloud is shifted rigidly by a bias in the volume frame (stands in for camera pose error or a stereo depth offset). Noise 0.2 mm, 30% of points, J refitted without the tested case. Mean remaining pivot error, injected 1.00 mm, no bias gives 0.35:

| Bias size (mm) | along x | along y | along z | along (1,1,1)/sqrt3 |
|---|---|---|---|---|
| 0.25 | 0.46 | 0.45 | 0.44 | 0.46 |
| 0.5 | 0.77 | 0.64 | 0.63 | 0.76 |
| 1.0 | 1.46 | 1.13 | 1.10 | 1.41 |

Unlike random noise, a rigid bias passes through to the pivot estimate (through the inverse of J, so it can grow by up to about 1.5x on the weakest axis). Break-even, where the corrected error equals the uncorrected 1 mm, is a bias of roughly 0.7 to 0.9 mm. The tip-based pose has about 1.4 mm rms residual and shares the pivot error, so it is at or past break-even for a 1 mm error.

This is why the pose, not the stereo noise, is the limiting item; a hand-eye capture with the rig (Farouk) is what would fix it.

## Cloud in the volume frame (2026-12-27)

`cloud_to_volume.py` maps the stereo channel at 228 s through the tip-based camera pose and the P1 registration into the phantom volume frame, and compares it with the post-drill CT.

- **Voxel axes.** Tracked tip positions while drilling (116 to 224 s) fall on the really drilled stone with no axis flip between the CT segmentation grid and the volume frame: median 0.18 mm, 93% within the burr radius. The next best flip gives 0.26 mm and 58%.
- **Channel against CT.** Distance from the stereo channel points to the real cavity wall or floor: median 1.03 mm, p90 2.21 mm.
- **Leftover rigid error.** A translation-only fit moves the cloud 1.9 mm (volume x -1.4, y -0.15, z 1.3 mm) and leaves a 0.74 mm median. A partial channel can slide, so treat the vector as rough.
- **Video to bag offset.** Fitting the two halves of the recording separately (84 to 155 s, 155 s on) both peak at -0.08 s, so bag = video - 0.08 s (P1 only). The saved pose was refit at -0.08 s on 2026-12-28; the numbers here use it.
- **Sim world.** For P1 it is the tower marker frame (`check_sim_world.py`, see ALIGNMENT.md).

The alignment error is above the 0.7 to 0.9 mm break-even, so this pose cannot drive the correction.

## Method and camera-pose options (2026-12-28)

`compare_options.py` reruns the simulator with each corrected trajectory. Rigid point-to-plane
ICP beat translation-only ICP, and a camera pose estimated from the drill tip gave no gain.
Numbers and limits are in [ALIGNMENT.md](ALIGNMENT.md), section 2.

