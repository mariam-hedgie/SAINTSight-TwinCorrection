#!/usr/bin/env python3
"""Microscope camera pose in the tracker/sim world from detected drill tips.

Pairs each detected tip (3D, left rectified camera frame, mm, from detect_tip.py) with the
tracked tip (marker pose + pivot, from tracker_tips.py) at the same time, then fits
    tracker_tip_cam = R @ tracker_tip_world + t      (world -> camera)
The detected point is the end of the visible drill nose, not the burr, so the fit also has
one extra length L along the detected drill axis: nose + L * axis = R @ world + t.
RANSAC picks frames whose detection is right. Residuals and inlier counts are the check.
"""
import argparse

import numpy as np

LRANGE = (0.0, 15.0)
VIDEO_TO_BAG_S = 0.03  # bag time = video time + 0.03 s (from the calibration_sensitivity writeup)


def kabsch(A, B):
    """R, t minimising |R A + t - B| for matched rows A, B."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def fit_with_length(world, nose, axis, iters=20, lo=0.0, hi=15.0):
    """Alternate rigid fit and the closed-form L along the detected axis."""
    L = 0.0
    for _ in range(iters):
        R, t = kabsch(world, nose + L * axis)
        r = world @ R.T + t - nose  # what L*axis has to explain
        L = float(np.clip((r * axis).sum() / (axis * axis).sum(), lo, hi))
    return R, t, L


def residuals(world, nose, axis, R, t, L):
    return np.linalg.norm(world @ R.T + t - (nose + L * axis), axis=1)


def fit_once(det, tt, tip, offset, thresh, seed, quiet=False):
    tb = det[:, 0] + offset
    ok = (tb > tt[0]) & (tb < tt[-1])
    det, tb = det[ok], tb[ok]
    world = np.stack([np.interp(tb, tt, tip[:, k]) for k in range(3)], 1)
    nose, axis = det[:, 1:4], det[:, 4:7]
    n = len(det)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(1500):
        idx = rng.choice(n, 4, replace=False)
        R, t, L = fit_with_length(world[idx], nose[idx], axis[idx], iters=5, lo=LRANGE[0], hi=LRANGE[1])
        inl = residuals(world, nose, axis, R, t, L) < 2 * thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    R, t, L = fit_with_length(world[best], nose[best], axis[best], lo=LRANGE[0], hi=LRANGE[1])
    for _ in range(5):
        res = residuals(world, nose, axis, R, t, L)
        best = res < thresh
        R, t, L = fit_with_length(world[best], nose[best], axis[best], lo=LRANGE[0], hi=LRANGE[1])
    res = residuals(world, nose, axis, R, t, L)
    if quiet:
        print(f"inliers {best.sum()}/{n}, rms {np.sqrt((res[best] ** 2).mean()):.2f} mm")
        return None
    print(f"{n} frames with a detected tip; tracker tip spread (mm, std): {world.std(0).round(1)}")
    print(f"inliers {best.sum()}/{n} within {thresh} mm; residual mm: rms {np.sqrt((res[best] ** 2).mean()):.2f}, "
          f"median {np.median(res[best]):.2f}, max {res[best].max():.2f}")
    print(f"nose-to-burr length L = {L:.1f} mm")
    print("R (world -> camera):\n", R.round(4), "\nt (mm):", t.round(1))
    print("inlier times (s):", det[best, 0].astype(int).tolist())
    print("outlier times (s):", det[~best, 0].astype(int).tolist())
    print("residual by time (mm):", {int(x): round(float(r), 1) for x, r in zip(det[:, 0], res)})
    return R, t, L, best, det, res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tips_npz", help="detect_tip.py output")
    ap.add_argument("tracker_npz", help="tracker_tips.py output")
    ap.add_argument("--out", default="camera_pose.npz")
    ap.add_argument("--thresh", type=float, default=3.0, help="inlier distance, mm")
    ap.add_argument("--offset", type=float, default=VIDEO_TO_BAG_S)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t-min", type=float, default=0.0, help="video seconds; the camera moved at about 72 to 80 s")
    ap.add_argument("--t-max", type=float, default=1e9)
    ap.add_argument("--use", choices=["nose", "burr"], default="nose",
                    help="burr: use the detected ball centre (rows without one are dropped), L may be negative")
    ap.add_argument("--scan-lo", type=float, default=-1.0)
    ap.add_argument("--scan-hi", type=float, default=1.0)
    ap.add_argument("--scan-step", type=float, default=0.1)
    ap.add_argument("--scan-offset", action="store_true", help="try other video/bag offsets and print inliers")
    a = ap.parse_args()

    det = np.load(a.tips_npz)["rows"]
    trk = np.load(a.tracker_npz)
    tt, tip = trk["t"], trk["tip"] * 1000.0
    det = det[(det[:, 0] >= a.t_min) & (det[:, 0] <= a.t_max)]
    if a.use == "burr":
        det = det[np.isfinite(det[:, 12:15]).all(1)].copy()
        det[:, 1:4] = det[:, 12:15]
        global LRANGE
        LRANGE = (-6.0, 6.0)
    if a.scan_offset:
        for off in np.arange(a.scan_lo, a.scan_hi + 1e-9, a.scan_step):
            print(f"offset {off:+.2f} s: ", end="")
            fit_once(det, tt, tip, off, a.thresh, a.seed, quiet=True)
        return
    R, t, L, best, det, res = fit_once(det, tt, tip, a.offset, a.thresh, a.seed)
    np.savez(a.out, R=R, t_mm=t, L=L, inliers=best, times=det[:, 0], residual_mm=res)


if __name__ == "__main__":
    main()
