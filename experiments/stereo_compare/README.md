# Stereo comparison on channels of known depth

SGBM, FoundationStereo and Fast-FoundationStereo on rendered rectified pairs with exact ground truth: a textured
stone plate at about 460 mm with a 7 mm wide channel, 2, 4 and 6.5 mm deep, along and across
the baseline, plus a weak-texture and a high-noise case. Camera values are Juan's C2 rectified
pair, so depth is `Z = f B / (d + cx_right - cx_left)`.

```bash
# WSL, from this folder
~/fs_venv/bin/python compare.py --fs-dir ../../../external/FoundationStereo \
    --ckpt ~/fs_weights/pretrained_models/23-51-11
# Fast-FoundationStereo runs on its own (its package names clash with FoundationStereo's)
~/fs_venv/bin/python compare.py --ffs-dir ../../../external/Fast-FoundationStereo \
    --ffs-ckpt ~/ffs_weights/23-36-37/model_best_bp2_serialize.pth --out results/compare_ffs.csv
python p1_compare.py --help   # the same methods on real P1 frames
python -m pytest -q      # renderer and scorer checks (needs cv2, scipy, pytest)
```

## Results (2026-12-29, 8 cases, `results/compare.csv` and `results/compare_ffs.csv`)

Median absolute depth error against ground truth, range over cases, mm:

| Method | plate | channel floor | channel walls | measured depth, worst error | pixels with depth | time per frame |
|---|---|---|---|---|---|---|
| SGBM, full resolution | 0.14 | 0.14 to 0.15 | 0.10 to 0.55 | 0.03 | 96 to 97% | 0.07 to 0.09 s (CPU) |
| SGBM, half resolution | 0.29 to 0.30 | 0.27 to 0.34 | 0.20 to 0.68 | 0.08 | 96 to 97% | 0.013 to 0.016 s (CPU) |
| FoundationStereo, half resolution | 0.01 to 0.02 | 0.01 to 0.03 | 0.12 to 0.56 (weak texture 2.7) | 0.03 | 100% | 1.0 to 1.2 s |
| Fast-FoundationStereo, half resolution | 0.01 | 0.01 to 0.02 | 0.19 to 1.5 (weak texture 5.5) | 0.02 | 100% | 0.11 to 0.13 s |
| Fast-FoundationStereo, full resolution | 0.005 to 0.01 | 0.006 to 0.02 | 0.03 to 0.22 | 0.02 | 100% | 0.41 to 0.48 s |

"Measured depth" is the floor below a plane fitted to the plate, as `real_cavity.py` does it.

- FoundationStereo's error on the plate and floor is 5 to 14 times smaller than full-resolution SGBM's.
- Fast-FoundationStereo at full resolution is the most accurate, mainly at the channel walls. At
  half resolution it is worse than FoundationStereo on the walls and about the same elsewhere.
- Every method reads the 6.5 mm channel as 6.43 to 6.52 mm.
- Times are from a rerun on an idle RTX 5070 Ti; the errors are the same as in the first run.
- Fast-FoundationStereo uses checkpoint `23-36-37` (its largest) with 8 iterations;
  FoundationStereo uses `23-51-11` with 32.
- Full-resolution FoundationStereo was not run: an attempt with the GPU shared stalled.

## P1 frames (2026-12-29, `results/p1_compare.csv`)

Frames at 100 s (before drilling, plane reference), 196 and 228 s, rectified once with `rectify()`
so every method gets the same images. Scored with `real_cavity.py` and `cloud_to_volume.py`
(`p1_compare.py`).

| Method | time per frame | pixels with depth | flat stone noise, 196 / 228 s | channel depth, 196 / 228 s | distance to CT at 228 s, median / p90 |
|---|---|---|---|---|---|
| SGBM, full resolution | 0.08 to 0.09 s (CPU) | 24 to 27% | no channel found | none | none |
| SGBM, half resolution | 0.016 s (CPU) | 41 to 55% | 0.56 / 0.99 mm | no usable channel | not meaningful |
| FoundationStereo, half resolution | 1.1 s | 100% | 0.36 / 0.41 mm | 4.4 / 5.5 mm | 1.03 / 2.21 mm |
| Fast-FoundationStereo, half resolution | 0.11 s | 100% | 0.26 / 0.38 mm | 4.3 / 5.1 mm | 1.25 / 2.28 mm |
| Fast-FoundationStereo, full resolution | 0.42 s | 100% | 0.21 / 0.33 mm | 4.2 / 5.5 mm | 1.05 / 2.23 mm |

- These are from the fixed stone outline (2027-01-01); the old one missed about half of the channel.
- The three networks are close on P1. Distance to CT is dominated by the camera pose (a shift of
  1.9 to 2.3 mm brings each to 0.69 to 0.78 mm median), so it does not separate them.
- The post-drill CT reads 6.6 mm measured the same way (`../phantom_shape/channel_depth.py`); every network reads less.
- SGBM fails on the real stone, which has very little texture. Feature matches also show the
  rectified pair about 2 px off vertically (median of 171 matches at 100 s), probably because the
  calibration is from another session. Its settings are those of the synthetic test, not tuned here.
  The `ct_*` and channel columns for SGBM half in the CSV come from a blob under 40 mm2.
- **Which to use:** Fast-FoundationStereo at full resolution. It is clearly best on the synthetic
  channel walls, about 2.5 times faster than FoundationStereo, and about as good on P1.
  The flat-stone noise does not clearly favour either on P1.

## What this does not show

- The pairs are ideal: exact calibration, matte surface, rich texture, no glare, powder, water,
  blur or tools. Real errors will be larger, and a calibration error is not in these numbers
  ([calib_errors.md](calib_errors.md) covers that).
- On real P1, FoundationStereo gave 5.5 mm where the CT gives 6.6 mm. This test gives no
  sign that stereo smoothing of a 7 mm slot causes that. It does not say what does.
- One plate geometry, straight channel, one noise draw per case.

## Downloads (2026-12-28, outside this repo)

- `external/Fast-FoundationStereo` (NVlabs `476f424`), weights in WSL `~/ffs_weights/23-36-37`.
- `external/DROID-SLAM` (princeton-vl `2dfd39f`, with submodules), weights in WSL
  `~/droid_weights/droid.pth`. Built and run, see below.

## DROID-SLAM

It has its own environment, WSL `~/droid_venv` (PyTorch 2.11.0+cu130, to match the CUDA 13.1
toolkit). The build is a copy in `~/droid_build`, with `thirdparty/lietorch/setup.py` patched to
compile for `sm_120` only, because CUDA 13 dropped some of the architectures it listed. All three
extensions compile and a lietorch `SE3.exp` call runs on the GPU. DROID-SLAM's README asks for
11 GB of GPU memory.

`droid_run.py` renders a 48-frame camera loop over the 6.5 mm channel and tracks it. Run it from
this folder in WSL:

```bash
~/droid_venv/bin/python droid_run.py --droid-dir ~/droid_build --weights ~/droid_weights/droid.pth
```

Result (`results/droid.txt`): 55 mm of camera travel, 15 keyframes, peak GPU memory 4.3 GB.

| Camera position error | rms, mm |
|---|---|
| from the first frame | 1.25 (max 3.06) |
| after rigid alignment | 0.86 |
| assuming the camera never moved | 11.5 |

Two runs gave 1.25 and 1.28 mm. This is an ideal static scene with exact calibration, no tool, no
glare and no drilling, and the camera only translates. It shows the code runs on this narrow
field of view, not how accurate it would be on P1.
