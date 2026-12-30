# Effect of camera calibration errors on stereo depth

`calib_errors.py`, 2026-12-29. The rendered 6.5 mm channel (`render.pair`, channel across the
baseline) keeps correct images. One disparity map is converted to depth with one wrong value
at a time. A rotation between the eyes warps the right image, which is then matched again.

Run with Fast-FoundationStereo at full resolution, the method chosen on P1 and the synthetic
cases.

| Error | depth off by 0.5 mm at | what happens |
|---|---|---|
| focal length | 0.11% | whole surface shifts, 0.46 mm per 0.1% |
| baseline | 0.11% | same as focal length |
| principal point difference between eyes | 0.59 px | 0.84 mm per px |
| right eye rotation about y (vertical axis) | 0.0036 deg | acts like a principal point error, 1.4 mm at 0.01 deg |
| right eye rotation about x | more than 0.02 deg | under 0.02 mm shift |
| right eye rotation about z (roll) | more than 0.02 deg | under 0.1 mm error |

Sanity checks: at 460 mm a 1 px principal point error moves depth 0.84 mm, and a 0.1% focal
length error 0.46 mm, as expected.

- **Channel depth is hardly affected.** Across all single errors it stays within 0.08 mm of
  its true value. These errors move the whole surface; they do not change the cavity's shape
  much. That matters for where the cavity is, not how deep it reads.
- **All errors together**, random signs, 10 draws per level (level n takes the n-th size of
  each error, or its largest): median shift 0.29 mm at level 1 (worst draw 0.97 mm), 1.2 mm
  at level 2, 2.5 mm at level 3 and 4.5 mm at levels 4 and 5 (worst 10.4 mm). Channel depth
  error stays under 0.23 mm.
- **The x rotation depends on the matcher.** With SGBM, 0.02 deg about x left only about a
  quarter of the pixels (`results/calib_errors_sgbm_full.csv`); the network keeps all of them.

Rows: `results/calib_errors_fast_foundation_full.csv`. Plots:
`results/calib_errors_fast_foundation_full/`, one per error, with the median absolute depth error
against ground truth and the channel depth error. The 0.5 mm limits use the shift from the
unperturbed map. The same run with SGBM is in the `calib_errors_sgbm_full` files.

Not covered: distortion, a vertical principal point difference (close to a rotation about x),
and any real image effect.

## Commands (WSL, this folder)

```bash
~/fs_venv/bin/python calib_errors.py --method fast_foundation_full \
    --ffs-dir ../../../external/Fast-FoundationStereo \
    --ffs-ckpt ~/ffs_weights/23-36-37/model_best_bp2_serialize.pth
python3 calib_errors.py --method fast_foundation_full --plot-only   # fs_venv has no matplotlib
python3 calib_errors.py --method sgbm_full                          # CPU only
```
