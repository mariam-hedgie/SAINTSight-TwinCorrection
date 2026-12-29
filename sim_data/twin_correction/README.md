# Stereo reconstruction and twin correction

From a stereo image pair to a corrected twin. Functions marked "in progress" have a fixed
interface and raise `NotImplementedError`. Their tests in `sim_data/tests/test_stereo_correction.py`
are skipped until the function is written, then run without any change to the test file.

| Step | File | Input | Output | Status |
|---|---|---|---|---|
| Tracker error model | `tracker_error.py` | drill marker poses | poses with added error | done |
| Stereo calibration | `calibrate.py` | ChArUco image pairs | intrinsics, `R`, `T` | in progress |
| Stereo to 3D points | `reconstruct.py` | image pair, calibration | points, camera frame | in progress |
| CT anchor | `ct_anchor.py` | landmarks, intact surface | `camera_to_phantom` | in progress |
| Pose tracking on intact bone | `track_pose.py` | frame, keyframe | updated `camera_to_phantom` | in progress |
| Alignment on undrilled bone | `align_undrilled.py` | cloud, intact surface, removed bone | cloud correction and its uncertainty | in progress |
| Cavity alignment | `correct_twin.py` | clouds, twin surface | corrected removed bone | done: translation and rigid ICP on a whole clip |
| When to correct | `when_to_correct.py` | gap, uncertainty, confidence | yes or no | in progress |
| Fixed-error fit on stereo | `fixed_error.py` | cloud before and after drilling, drill poses | pivot and registration offsets | in progress |
| Online loop | `online.py` | tracker and image streams | corrected twin over time | planned |

## Conventions

- Metres, seconds and pixels between functions. `experiments/fixed_error_fit/fit.py` and the P1
  scripts in `experiments/correction_loop` use millimetres, so convert at the call.
- Camera frame: left rectified camera, x right, y down, z away from the camera.
- Phantom frame: CT volume frame, origin at the volume centre, as in `saintsim/voxels.py`.
- `camera_to_phantom` is a 4 x 4 matrix: `x_phantom = R @ x_camera + t`.
- Point sets are (N, 3) arrays, one point per row.
- Nothing here reads a run's `sealed/` folder. Only the scoring scripts do.

```bash
python3 -m pytest sim_data/tests/test_stereo_correction.py -q -rs
```
