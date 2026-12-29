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

## Results (2026-12-28, 8 cases, `results/compare.csv` and `results/compare_ffs.csv`)

Median absolute depth error against ground truth, range over cases, mm:

| Method | plate | channel floor | channel walls | measured depth, worst error | pixels with depth | time per frame |
|---|---|---|---|---|---|---|
| SGBM, full resolution | 0.14 | 0.14 to 0.15 | 0.10 to 0.55 | 0.03 | 96 to 97% | 0.11 to 0.15 s (CPU) |
| SGBM, half resolution | 0.29 to 0.30 | 0.27 to 0.34 | 0.20 to 0.68 | 0.08 | 96 to 97% | 0.02 s (CPU) |
| FoundationStereo, half resolution | 0.01 to 0.02 | 0.01 to 0.03 | 0.12 to 0.56 (weak texture 2.7) | 0.03 | 100% | 3.3 to 5.4 s, see below |
| Fast-FoundationStereo, half resolution | 0.01 | 0.01 to 0.02 | 0.19 to 1.5 (weak texture 5.5) | 0.02 | 100% | 0.35 to 0.54 s, see below |
| Fast-FoundationStereo, full resolution | 0.005 to 0.01 | 0.006 to 0.02 | 0.03 to 0.22 | 0.02 | 100% | 1.1 to 1.4 s, see below |

"Measured depth" is the floor below a plane fitted to the plate, as `real_cavity.py` does it.

- FoundationStereo's error on the plate and floor is 5 to 14 times smaller than full-resolution SGBM's.
- Fast-FoundationStereo at full resolution is the most accurate, mainly at the channel walls. At
  half resolution it is worse than FoundationStereo on the walls and about the same elsewhere.
- Every method reads the 6.5 mm channel as 6.43 to 6.52 mm.
- **The network times are not usable.** Another training job held the GPU at about 90%
  during the run. Rerun on an idle GPU before quoting a time.
- Fast-FoundationStereo uses checkpoint `23-36-37` (its largest) with 8 iterations;
  FoundationStereo uses `23-51-11` with 32.
- Full-resolution FoundationStereo was not run: an attempt stalled for over 10 minutes with the
  GPU shared, probably out of free memory.

## P1 frames (2026-12-28, partial, `results/p1_compare.csv`)

Frames at 100 s (before drilling, plane reference), 196 and 228 s, rectified once with `rectify()`
so every method gets the same images. Scored with `real_cavity.py` and `cloud_to_volume.py`
(`p1_compare.py`).

| Method | time per frame | pixels with depth | flat stone noise (196 / 228 s) | channel area, depth at 228 s | distance to CT, median / p90 |
|---|---|---|---|---|---|
| SGBM, full resolution | 0.20 to 0.25 s (CPU, shared) | 24 to 27% | no channel found | none | none |
| SGBM, half resolution | 0.03 s (CPU, shared) | 41 to 55% | 0.76 / 0.73 mm | 1.5 mm2, 2.4 mm (noise, not the channel) | 7.5 / 8.4 mm (not meaningful) |
| FoundationStereo, half resolution | pending | 100% | 0.11 / 0.12 mm | 185 mm2, 5.2 mm | 1.33 / 2.51 mm |
| Fast-FoundationStereo, half and full | pending | pending | pending | pending | pending |

- SGBM fails on the real stone, which has very little texture. Feature matches also show the
  rectified pair about 2 px off vertically (median of 171 matches at 100 s), probably because the
  calibration is from another session. Its settings are those of the synthetic test, not tuned here.
- The FoundationStereo row uses the disparities saved by the 2026-12-21 batch run (same rectified
  images, checked byte for byte). Fast-FoundationStereo and all network times wait for an idle GPU.
- The camera pose was fitted on FoundationStereo clouds, so distance to CT may favour it.

## What this does not show

- The pairs are ideal: exact calibration, matte surface, rich texture, no glare, powder, water,
  blur or tools. Real errors will be larger, and a calibration error is not in these numbers.
- On real P1, FoundationStereo gave 5.2 mm for a channel given as 6 to 7 mm. This test gives no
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
