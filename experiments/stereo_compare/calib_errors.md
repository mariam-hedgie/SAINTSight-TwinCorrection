# Effect of camera calibration errors on stereo depth

`calib_errors.py`, 2026-12-29. The rendered 6.5 mm channel (`render.pair`, channel across the
baseline) keeps correct images. One disparity map is converted to depth with one wrong value
at a time. A rotation between the eyes warps the right image, which is then matched again.

**Preliminary: run with full-resolution SGBM** because the GPU was in use. The focal length,
baseline and principal point rows depend only on the depth formula. The rotation rows depend
on the matcher and need the rerun with the best network.

| Error | depth off by 0.5 mm at | what happens |
|---|---|---|
| focal length | 0.11% | whole surface shifts, 0.46 mm per 0.1% |
| baseline | 0.11% | same as focal length |
| principal point difference between eyes | 0.59 px | 0.84 mm per px |
| right eye rotation about y (vertical axis) | 0.0036 deg | acts like a principal point error, 1.5 mm at 0.01 deg |
| right eye rotation about x | about 0.016 deg | no shift up to 0.01 deg, then SGBM loses most pixels (26% left at 0.02 deg) |
| right eye rotation about z (roll) | more than 0.02 deg | no visible effect in the range tested |

Sanity checks: at 460 mm a 1 px principal point error moves depth 0.84 mm, and a 0.1% focal
length error 0.46 mm, as expected.

- **Channel depth is hardly affected.** Across all single errors it stays within 0.13 mm of
  its true value. These errors move the whole surface; they do not change the cavity's shape
  much. That matters for where the cavity is, not how deep it reads.
- **All errors together**, random signs, 10 draws per level (level n takes the n-th size of
  each error, or its largest): median shift 0.23 mm at level 1 (worst draw 0.83 mm), 1.3 mm
  at level 2, 2.6 mm at level 3. From level 4 some draws lose most pixels. Channel depth error
  stays under 0.3 mm.

Rows: `results/calib_errors_sgbm_full.csv`. Plots: `results/calib_errors_sgbm_full/`, one per
error, with the median absolute depth error against ground truth (includes the matcher's own
0.14 mm) and the channel depth error. The 0.5 mm limits use the shift from the unperturbed map.

Not covered: distortion, a vertical principal point difference (close to a rotation about x),
and any real image effect.

## Commands (WSL, this folder)

```bash
python3 calib_errors.py --method sgbm_full
~/fs_venv/bin/python calib_errors.py --method fast_foundation_full \
    --ffs-dir ../../../external/Fast-FoundationStereo \
    --ffs-ckpt ~/ffs_weights/23-36-37/model_best_bp2_serialize.pth
python3 calib_errors.py --method fast_foundation_full --plot-only   # fs_venv has no matplotlib
```
