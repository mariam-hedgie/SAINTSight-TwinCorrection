#!/usr/bin/env python3
"""SGBM against FoundationStereo on rendered channels of known depth.

  ~/fs_venv/bin/python compare.py --fs-dir ../../../external/FoundationStereo \
      --ckpt ~/fs_weights/pretrained_models/23-51-11
  ~/fs_venv/bin/python compare.py --ffs-dir ../../../external/Fast-FoundationStereo \
      --ffs-ckpt ~/ffs_weights/23-36-37/model_best_bp2_serialize.pth --out results/compare_ffs.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

import render as R

HERE = Path(__file__).resolve().parent
CASES = [(f"d{d}_{a}", dict(depth=d, along=a)) for d in (2.0, 4.0, 6.5) for a in ("x", "y")]
CASES += [("d6.5_y_weak_texture", dict(depth=6.5, along="y", contrast=0.15)),
          ("d6.5_y_noisy", dict(depth=6.5, along="y", noise=8.0))]


def sgbm(left, right, scale):
    """OpenCV semi-global matching; disparity returned at full resolution, NaN where invalid."""
    a, b = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in (left, right))
    if scale != 1:
        a, b = (cv2.resize(i, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for i in (a, b))
    block, n = 5, int(128 * scale)
    m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=n, blockSize=block,
                              P1=8 * block**2, P2=32 * block**2, disp12MaxDiff=1,
                              uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                              mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    # Pad on the left so the first n columns can still be matched.
    pad = lambda i: cv2.copyMakeBorder(i, 0, 0, n, 0, cv2.BORDER_CONSTANT)
    d = m.compute(pad(a), pad(b))[:, n:].astype(np.float32) / 16
    d[d <= 0] = np.nan
    return upscale(d, scale)


def upscale(d, scale):
    if scale == 1:
        return d
    return cv2.resize(d, (R.W, R.H), interpolation=cv2.INTER_NEAREST) / scale


def fit_plane(x, y, z, rounds=4):
    A = np.column_stack([x, y, np.ones_like(x)])
    keep = np.ones(len(z), bool)
    for _ in range(rounds):
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        res = z - A @ coef
        keep = np.abs(res) < max(3 * 1.4826 * np.median(np.abs(res)), 1e-6)
    return coef


def score(disp, gt):
    """Depth errors in mm against ground truth. Margins keep edges out of the plate and floor."""
    with np.errstate(invalid="ignore", divide="ignore"):
        z = R.F * R.BASE / (disp + R.DOFFS)
    ok = np.isfinite(z) & (disp > 0)
    px = R.Z0 / R.F                                             # mm per pixel
    near = lambda mask, mm: binary_dilation(mask, iterations=int(mm / px))
    plate = ~near(gt["profile"] > 0, 1.0)
    floor = binary_erosion(gt["profile"] >= 1, iterations=int(0.5 / px))
    err = z - gt["z"]
    # Channel depth the way it is measured on a real cloud: floor below a plane fitted to the plate.
    x = (np.arange(R.W)[None] - R.CX_L) * z / R.F
    y = (np.arange(R.H)[:, None] - R.CY) * z / R.F
    sel = plate & ok
    coef = fit_plane(x[sel][::20], y[sel][::20], z[sel][::20])
    f = floor & ok
    measured = np.median(z[f] - (coef[0] * x[f] + coef[1] * y[f] + coef[2])) if f.any() else np.nan
    abs_med = lambda m: float(np.median(np.abs(err[m & ok]))) if (m & ok).any() else np.nan
    return dict(plate_abs_mm=abs_med(plate), floor_abs_mm=abs_med(floor),
                floor_bias_mm=float(np.median(err[f])) if f.any() else np.nan,
                wall_abs_mm=abs_med((gt["profile"] > 0) & (gt["profile"] < 1)),
                channel_depth_mm=float(measured),
                floor_valid=float(f.sum() / floor.sum()), valid=float(ok.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fs-dir")
    ap.add_argument("--ckpt")
    ap.add_argument("--fs-scales", type=float, nargs="+", default=[0.5])
    ap.add_argument("--ffs-dir", help="run only Fast-FoundationStereo (separate process, see ffs.py)")
    ap.add_argument("--ffs-ckpt")
    ap.add_argument("--ffs-scales", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--out", default=str(HERE / "results" / "compare.csv"))
    a = ap.parse_args()

    methods = {"sgbm_full": lambda l, r: sgbm(l, r, 1), "sgbm_half": lambda l, r: sgbm(l, r, 0.5)}
    if a.ffs_dir:
        import ffs
        net = ffs.load(a.ffs_dir, a.ffs_ckpt)
        methods = {("fast_foundation_half" if s == 0.5 else "fast_foundation_full" if s == 1 else f"fast_foundation_x{s:g}"):
                   (lambda l, r, s=s: upscale(ffs.disparity(net, l, r, scale=s), s)) for s in a.ffs_scales}
    elif a.fs_dir:
        sys.path.insert(0, str(HERE.parent / "correction_loop"))
        import torch
        import stereo_depth as S
        model = S.load_model(a.fs_dir, a.ckpt)
        for s in a.fs_scales:
            name = "foundation_half" if s == 0.5 else f"foundation_x{s:g}"
            methods[name] = lambda l, r, s=s: upscale(S.disparity(model, l, r, scale=s), s)

    rows, warm = [], set()
    for case, kw in CASES:
        left, right, gt = R.pair(**kw)
        for name, run in list(methods.items()):
            try:
                if name not in warm:                # first call pays for start-up, not timed
                    run(left, right)
                    warm.add(name)
                t = time.perf_counter()
                disp = run(left, right)
                seconds = time.perf_counter() - t
            except RuntimeError as e:
                print(f"{name} failed: {str(e).splitlines()[0]}")
                del methods[name]
                continue
            row = dict(case=case, method=name, true_depth_mm=kw["depth"], **score(disp, gt), seconds=seconds)
            rows.append(row)
            print(" ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row.values()), flush=True)

    Path(a.out).parent.mkdir(exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
